#include "OcrRunner.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace
{
	using Clock = std::chrono::high_resolution_clock;
	double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

	bool elemOf(ONNXTensorElementDataType t, TensorElem& e)
	{
		switch (t)
		{
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:	e = TensorElem::F32; return true;
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:	e = TensorElem::F16; return true;
			default: return false;
		}
	}
}

OcrRunner::~OcrRunner()
{
	if (myDevCrops)
		cudaFree(myDevCrops);
	if (myHost)
		cudaFreeHost(myHost);
}

bool OcrRunner::readFloats(const TensorSlot& s, size_t count, std::vector<float>& out, cudaStream_t stream, std::string& err)
{
	const bool half = s.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
	if (!half && s.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
	{
		err = "OCR: output '" + s.name + "' is " + ortTypeName(s.type) + ", expected float";
		return false;
	}
	const size_t bytes = count * (half ? 2 : 4);
	if (bytes > myHostBytes)
	{
		if (myHost)
			cudaFreeHost(myHost);
		myHost = nullptr;
		myHostBytes = 0;
		if (cudaMallocHost(&myHost, bytes) != cudaSuccess)
		{
			err = "OCR: cudaMallocHost failed";
			return false;
		}
		myHostBytes = bytes;
	}
	cudaMemcpyAsync(myHost, s.device, bytes, cudaMemcpyDeviceToHost, stream);
	if (cudaStreamSynchronize(stream) != cudaSuccess)
	{
		err = std::string("OCR: read-back failed: ") + cudaGetErrorString(cudaGetLastError());
		return false;
	}
	out.resize(count);
	if (half)
	{
		const __half* h = static_cast<const __half*>(myHost);
		for (size_t i = 0; i < count; i++)
			out[i] = __half2float(h[i]);
	}
	else
		std::copy_n(static_cast<const float*>(myHost), count, out.begin());
	return true;
}

bool OcrRunner::run(const OnnxEngine& det, const Letterbox& lb, OnnxEngine& rec, const std::vector<std::string>& chars,
	cudaSurfaceObject_t src, TexFormat fmt, int srcW, int srcH, const OcrOptions& opt, cudaStream_t stream, std::string& err)
{
	myLines.clear();
	myCrops.clear();
	myPostMs = myRecMs = 0.0;
	auto t0 = Clock::now();

	// The probability map: [1, 1, H, W] (or [1, H, W]), the letterboxed input's size.
	const TensorSlot& map = det.outputs()[0];
	const auto& ms = map.shape;
	if (ms.size() < 3 || ms.size() > 4 || ms[0] != 1 || (ms.size() == 4 && ms[1] != 1))
	{
		err = "OCR: the detector's output " + shapeString(ms) + " isn't a probability map [1, 1, H, W] (PaddleOCR DB)";
		return false;
	}
	const int mapH = (int)ms[ms.size() - 2], mapW = (int)ms[ms.size() - 1];
	if (!readFloats(map, (size_t)mapW * mapH, myMap, stream, err))
		return false;
	std::vector<ocr::TextBox> boxes = ocr::dbBoxes(myMap.data(), mapW, mapH, opt.db);
	// Map px -> model input px -> source px (letterbox undone), clamped to the image.
	const float kx = (float)lb.dstW / mapW, ky = (float)lb.dstH / mapH;
	for (ocr::TextBox& b : boxes)
		for (int k = 0; k < 4; k++)
		{
			b.pts[k * 2] = std::clamp((b.pts[k * 2] * kx - lb.padX) / lb.scaleX, 0.f, (float)srcW);
			b.pts[k * 2 + 1] = std::clamp((b.pts[k * 2 + 1] * ky - lb.padY) / lb.scaleY, 0.f, (float)srcH);
		}
	ocr::sortReadingOrder(boxes);
	if ((int)boxes.size() > opt.maxLines)
		boxes.resize((size_t)opt.maxLines);
	myPostMs = msSince(t0);
	if (boxes.empty())
		return true;

	// Recognizer input [B, 3, H, W]: each crop at the model's height, its own aspect, padded with 0.
	auto t1 = Clock::now();
	const TensorSlot& in = rec.inputs()[0];
	InputLayout layout;
	if (in.shape.size() != 4 || in.shape[1] != 3 || !elemOf(in.type, layout.elem))
	{
		err = "OCR: the recognizer's input " + shapeString(in.shape) + " " + ortTypeName(in.type) + " isn't [B, 3, H, W] float";
		return false;
	}
	layout.nhwc = false;
	layout.bgr = true;	// PaddleOCR reads images with OpenCV
	const int B = (int)std::max<int64_t>(1, in.shape[0]), recH = (int)in.shape[2], recW = (int)in.shape[3];
	for (const ocr::TextBox& b : boxes)
	{
		ocr::CropRect r = ocr::cropRect(b);
		if (r.w < 2.f || r.h < 2.f)
			continue;
		CropBox c{ r.cx - r.w * 0.5f, r.cy - r.h * 0.5f, r.cx + r.w * 0.5f, r.cy + r.h * 0.5f };
		c.cosA = std::cos(r.angle);
		c.sinA = std::sin(r.angle);
		c.replicate = 1;
		c.fillW = std::min(1.f, std::ceil(recH * r.w / r.h) / recW);
		myCrops.push_back(c);
		OcrLine line;
		std::copy_n(b.pts, 8, line.pts);
		line.boxScore = b.score;
		line.angle = r.angle;
		myLines.push_back(line);
	}
	const int n = (int)myCrops.size();
	if (n > myDevCropsCap)
	{
		if (myDevCrops)
			cudaFree(myDevCrops);
		myDevCrops = nullptr;
		myDevCropsCap = 0;
		if (cudaMalloc(&myDevCrops, (size_t)n * sizeof(CropBox)) != cudaSuccess)
		{
			err = "OCR: cudaMalloc failed for the crops";
			return false;
		}
		myDevCropsCap = n;
	}
	if (n > 0)
		cudaMemcpyAsync(myDevCrops, myCrops.data(), (size_t)n * sizeof(CropBox), cudaMemcpyHostToDevice, stream);
	InputNorm norm = makeInputNorm(InputNormKind::Signed);	// (x - 0.5) / 0.5
	for (int start = 0; start < n; start += B)
	{
		const int m = std::min(B, n - start);
		cudaError_t ce = launchCropPreprocess(src, fmt, srcW, srcH, myDevCrops + start, m, B, norm, layout, in.device,
			recW, recH, stream);
		if (ce != cudaSuccess)
		{
			err = std::string("OCR: crop kernel failed: ") + cudaGetErrorString(ce);
			return false;
		}
		if (!rec.run(err, true))
			return false;
		const TensorSlot& out = rec.outputs()[0];
		if (out.shape.size() != 3 || out.shape[0] < m)
		{
			err = "OCR: the recognizer's output " + shapeString(out.shape) + " isn't [B, T, classes]";
			return false;
		}
		const int T = (int)out.shape[1], C = (int)out.shape[2];
		if (C != (int)chars.size())
		{
			err = "OCR: the recognizer has " + std::to_string(C) + " classes but the dictionary gives " +
				std::to_string(chars.size()) + " (its lines + blank + space): wrong dictionary for this model?";
			return false;
		}
		if (!readFloats(out, (size_t)m * T * C, myScores, stream, err))
			return false;
		for (int k = 0; k < m; k++)
		{
			ocr::TextResult t = ocr::ctcDecode(myScores.data() + (size_t)k * T * C, T, C, chars);
			myLines[(size_t)(start + k)].text = std::move(t.text);
			myLines[(size_t)(start + k)].conf = t.conf;
		}
	}
	// Empty reads (a box with no characters) and low-confidence ones go; crops() keeps every box.
	myLines.erase(std::remove_if(myLines.begin(), myLines.end(),
		[&](const OcrLine& l) { return l.text.empty() || l.conf < opt.minConf; }), myLines.end());
	myRecMs = msSince(t1);
	return true;
}
