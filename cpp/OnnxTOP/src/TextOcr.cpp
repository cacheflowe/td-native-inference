#include "TextOcr.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>

namespace ocr
{
	namespace
	{
		struct Pt
		{
			float x, y;
		};
		float cross(const Pt& o, const Pt& a, const Pt& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); }
		float dist(const Pt& a, const Pt& b) { return std::hypot(a.x - b.x, a.y - b.y); }

		// Andrew's monotone chain; pts sorted in place. Counter-clockwise in a y-up frame.
		std::vector<Pt> convexHull(std::vector<Pt>& pts)
		{
			std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
			if (pts.size() < 3)
				return pts;
			std::vector<Pt> h(pts.size() * 2);
			size_t k = 0;
			for (size_t i = 0; i < pts.size(); i++)
			{
				while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 0)
					k--;
				h[k++] = pts[i];
			}
			for (size_t i = pts.size() - 1, t = k + 1; i > 0; i--)
			{
				while (k >= t && cross(h[k - 2], h[k - 1], pts[i - 1]) <= 0)
					k--;
				h[k++] = pts[i - 1];
			}
			h.resize(k - 1);
			return h;
		}

		// cv2.minAreaRect by rotating calipers over the hull's edges: 4 corners and the shorter side.
		bool minAreaRect(const std::vector<Pt>& hull, Pt out[4], float& shortSide)
		{
			if (hull.size() < 3)
				return false;
			float best = 3.4e38f;
			for (size_t i = 0; i < hull.size(); i++)
			{
				const Pt& a = hull[i];
				const Pt& b = hull[(i + 1) % hull.size()];
				float len = dist(a, b);
				if (len < 1e-6f)
					continue;
				Pt e{ (b.x - a.x) / len, (b.y - a.y) / len }, n{ -e.y, e.x };
				float u0 = 3.4e38f, u1 = -3.4e38f, v0 = 3.4e38f, v1 = -3.4e38f;
				for (const Pt& p : hull)
				{
					float u = p.x * e.x + p.y * e.y, v = p.x * n.x + p.y * n.y;
					u0 = std::min(u0, u); u1 = std::max(u1, u);
					v0 = std::min(v0, v); v1 = std::max(v1, v);
				}
				float area = (u1 - u0) * (v1 - v0);
				if (area < best)
				{
					best = area;
					shortSide = std::min(u1 - u0, v1 - v0);
					const float us[4] = { u0, u1, u1, u0 }, vs[4] = { v0, v0, v1, v1 };
					for (int k = 0; k < 4; k++)
						out[k] = { us[k] * e.x + vs[k] * n.x, us[k] * e.y + vs[k] * n.y };
				}
			}
			return best < 3.4e38f;
		}

		// PaddleOCR's get_mini_boxes order: tl, tr, br, bl from the two leftmost and two rightmost.
		void orderCorners(const Pt in[4], float pts[8])
		{
			Pt p[4] = { in[0], in[1], in[2], in[3] };
			std::sort(p, p + 4, [](const Pt& a, const Pt& b) { return a.x < b.x; });
			const Pt& tl = p[1].y > p[0].y ? p[0] : p[1];
			const Pt& bl = p[1].y > p[0].y ? p[1] : p[0];
			const Pt& tr = p[3].y > p[2].y ? p[2] : p[3];
			const Pt& br = p[3].y > p[2].y ? p[3] : p[2];
			const Pt o[4] = { tl, tr, br, bl };
			for (int k = 0; k < 4; k++)
			{
				pts[k * 2] = o[k].x;
				pts[k * 2 + 1] = o[k].y;
			}
		}

		// Mean probability over the pixel centers inside the (convex) quad, like box_score_fast.
		float boxScore(const float* prob, int W, int H, const Pt q[4])
		{
			float x0 = q[0].x, x1 = q[0].x, y0 = q[0].y, y1 = q[0].y;
			for (int k = 1; k < 4; k++)
			{
				x0 = std::min(x0, q[k].x); x1 = std::max(x1, q[k].x);
				y0 = std::min(y0, q[k].y); y1 = std::max(y1, q[k].y);
			}
			const int xa = std::clamp((int)std::floor(x0), 0, W - 1), xb = std::clamp((int)std::ceil(x1), 0, W - 1);
			const int ya = std::clamp((int)std::floor(y0), 0, H - 1), yb = std::clamp((int)std::ceil(y1), 0, H - 1);
			double sum = 0.0;
			int count = 0;
			for (int y = ya; y <= yb; y++)
				for (int x = xa; x <= xb; x++)
				{
					Pt p{ (float)x, (float)y };
					bool pos = false, neg = false;
					for (int k = 0; k < 4; k++)
					{
						float c = cross(q[k], q[(k + 1) % 4], p);
						pos |= c > 0.5f;
						neg |= c < -0.5f;
					}
					if (pos && neg)
						continue;
					sum += prob[(size_t)y * W + x];
					count++;
				}
			return count ? (float)(sum / count) : 0.f;
		}
	}

	std::vector<TextBox> dbBoxes(const float* prob, int W, int H, const DbOptions& opt)
	{
		std::vector<TextBox> boxes;
		if (!prob || W <= 0 || H <= 0)
			return boxes;
		std::vector<int32_t> label((size_t)W * H, 0);
		for (size_t i = 0; i < label.size(); i++)
			label[i] = prob[i] > opt.thresh ? -1 : 0;	// -1: text, not visited yet
		std::vector<int32_t> stack, pixels;
		std::vector<int> rowMin, rowMax;
		int next = 1;
		for (int start = 0; start < W * H && (int)boxes.size() < opt.maxBoxes; start++)
		{
			if (label[start] != -1)
				continue;
			// 8-connected component (cv2.findContours' outer contours on the mask).
			const int id = next++;
			pixels.clear();
			stack.assign(1, start);
			label[start] = id;
			int ymin = H, ymax = -1;
			while (!stack.empty())
			{
				const int p = stack.back();
				stack.pop_back();
				pixels.push_back(p);
				const int px = p % W, py = p / W;
				ymin = std::min(ymin, py);
				ymax = std::max(ymax, py);
				for (int dy = -1; dy <= 1; dy++)
					for (int dx = -1; dx <= 1; dx++)
					{
						const int x = px + dx, y = py + dy;
						if ((dx || dy) && x >= 0 && y >= 0 && x < W && y < H && label[(size_t)y * W + x] == -1)
						{
							label[(size_t)y * W + x] = id;
							stack.push_back(y * W + x);
						}
					}
			}
			if (pixels.size() < 4)
				continue;
			// Each row's extremes carry the hull.
			rowMin.assign((size_t)(ymax - ymin + 1), W);
			rowMax.assign((size_t)(ymax - ymin + 1), -1);
			for (int p : pixels)
			{
				const int r = p / W - ymin, x = p % W;
				rowMin[r] = std::min(rowMin[r], x);
				rowMax[r] = std::max(rowMax[r], x);
			}
			std::vector<Pt> pts;
			for (int r = 0; r <= ymax - ymin; r++)
			{
				pts.push_back({ (float)rowMin[r], (float)(r + ymin) });
				if (rowMax[r] != rowMin[r])
					pts.push_back({ (float)rowMax[r], (float)(r + ymin) });
			}
			Pt rect[4];
			float shortSide = 0.f;
			if (!minAreaRect(convexHull(pts), rect, shortSide) || shortSide < opt.minSize)
				continue;
			const float score = boxScore(prob, W, H, rect);
			if (score < opt.boxThresh)
				continue;
			// Unclip: a rectangle offset by d is the rectangle grown by d on every side.
			const float w = dist(rect[0], rect[1]), h = dist(rect[1], rect[2]);
			const float d = w * h * opt.unclip / (2.f * (w + h));
			if (std::min(w, h) + 2.f * d < opt.minSize + 2.f)
				continue;
			const Pt c{ (rect[0].x + rect[2].x) * 0.5f, (rect[0].y + rect[2].y) * 0.5f };
			const Pt e{ (rect[1].x - rect[0].x) / w, (rect[1].y - rect[0].y) / w };
			const Pt n{ (rect[2].x - rect[1].x) / h, (rect[2].y - rect[1].y) / h };
			const float hw = w * 0.5f + d, hh = h * 0.5f + d;
			const float su[4] = { -1, 1, 1, -1 }, sv[4] = { -1, -1, 1, 1 };
			Pt grown[4];
			for (int k = 0; k < 4; k++)
				grown[k] = { c.x + su[k] * hw * e.x + sv[k] * hh * n.x, c.y + su[k] * hw * e.y + sv[k] * hh * n.y };
			TextBox b;
			orderCorners(grown, b.pts);
			b.score = score;
			boxes.push_back(b);
		}
		return boxes;
	}

	void sortReadingOrder(std::vector<TextBox>& boxes, float lineTolerance)
	{
		// PaddleOCR's sorted_boxes: by top-left y then x, then neighbours on one line (top-left y within
		// the tolerance) swapped into left-to-right order.
		std::sort(boxes.begin(), boxes.end(), [](const TextBox& a, const TextBox& b)
			{ return a.pts[1] < b.pts[1] || (a.pts[1] == b.pts[1] && a.pts[0] < b.pts[0]); });
		for (size_t i = 0; i + 1 < boxes.size(); i++)
			for (size_t j = i + 1; j > 0; j--)
			{
				TextBox& a = boxes[j - 1];
				TextBox& b = boxes[j];
				if (std::fabs(b.pts[1] - a.pts[1]) < lineTolerance && b.pts[0] < a.pts[0])
					std::swap(a, b);
				else
					break;
			}
	}

	CropRect cropRect(const TextBox& b)
	{
		const Pt tl{ b.pts[0], b.pts[1] }, tr{ b.pts[2], b.pts[3] }, br{ b.pts[4], b.pts[5] }, bl{ b.pts[6], b.pts[7] };
		CropRect r;
		r.cx = (tl.x + tr.x + br.x + bl.x) * 0.25f;
		r.cy = (tl.y + tr.y + br.y + bl.y) * 0.25f;
		r.w = std::max(dist(tl, tr), dist(bl, br));
		r.h = std::max(dist(tl, bl), dist(tr, br));
		r.angle = std::atan2(tr.y - tl.y, tr.x - tl.x);
		if (r.h >= 1.5f * r.w)
		{
			std::swap(r.w, r.h);
			r.angle += 1.5707963f;
		}
		return r;
	}

	bool loadDictionary(const std::string& path, std::vector<std::string>& chars, std::string& err)
	{
		chars.clear();
		std::ifstream f(path, std::ios::binary);
		if (!f)
		{
			err = "Can't read the dictionary " + path;
			return false;
		}
		chars.push_back("");	// CTC blank
		std::string line;
		while (std::getline(f, line))
		{
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			if (chars.size() == 1 && line.size() >= 3 && (unsigned char)line[0] == 0xEF && (unsigned char)line[1] == 0xBB)
				line.erase(0, 3);	// UTF-8 BOM
			chars.push_back(line);
		}
		chars.push_back(" ");
		return true;
	}

	TextResult ctcDecode(const float* probs, int T, int C, const std::vector<std::string>& chars)
	{
		TextResult r;
		double sum = 0.0;
		int kept = 0, last = -1;
		for (int t = 0; t < T; t++)
		{
			const float* row = probs + (size_t)t * C;
			const int best = (int)(std::max_element(row, row + C) - row);
			if (best != last && best != 0)
			{
				if (best < (int)chars.size())
					r.text += chars[(size_t)best];
				sum += row[best];
				kept++;
			}
			last = best;
		}
		r.conf = kept ? (float)(sum / kept) : 0.f;
		return r;
	}
}
