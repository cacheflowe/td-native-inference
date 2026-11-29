// OCR mode's CPU half (PaddleOCR PP-OCR): DB post-processing of the detector's probability map into
// rotated text boxes, and CTC decoding of the recognizer's per-step class scores into text. No
// TouchDesigner or CUDA dependencies, so onnxtop_tool runs the same code. The reference this
// follows is scripts/lab/ocr_reference.py (PaddleOCR's DBPostProcess and CTCLabelDecode).
#pragma once
#include <string>
#include <vector>

namespace ocr
{
	struct DbOptions
	{
		float	thresh = 0.3f;		// probability -> text pixel
		float	boxThresh = 0.6f;	// mean probability inside a box to keep it
		float	unclip = 1.5f;		// grow each box by area * unclip / perimeter (DB shrinks text regions)
		int		maxBoxes = 200;
		float	minSize = 3.f;		// shorter side, map px (after growing: minSize + 2)
	};

	// A rotated rectangle: corners tl, tr, br, bl (x, y pairs; top-down px), PaddleOCR's order.
	struct TextBox
	{
		float	pts[8] = {};
		float	score = 0.f;
	};

	// prob: the detector's output map, W x H, row-major top-down. Boxes in map px, reading order.
	std::vector<TextBox> dbBoxes(const float* prob, int W, int H, const DbOptions& opt);

	// Top to bottom, then left to right among boxes whose top-left corners are within lineTolerance
	// px vertically (PaddleOCR's sorted_boxes, 10 px in source pixels).
	void sortReadingOrder(std::vector<TextBox>& boxes, float lineTolerance = 10.f);

	// The rectangle for cropping a box: center, size along / across the text, angle of the text's
	// direction (radians, top-down image: positive turns +x toward +y). A box much taller than wide
	// is read top to bottom (PaddleOCR rotates such crops 90 degrees).
	struct CropRect
	{
		float	cx = 0.f, cy = 0.f, w = 0.f, h = 0.f, angle = 0.f;
	};
	CropRect cropRect(const TextBox& b);

	// One string per class index: 0 the CTC blank, 1..N the dictionary's lines, N+1 a space.
	bool loadDictionary(const std::string& path, std::vector<std::string>& chars, std::string& err);

	struct TextResult
	{
		std::string	text;
		float		conf = 0.f;	// mean probability of the kept characters
	};
	// probs: T x C (softmax output) for one crop. Greedy CTC: argmax per step, repeats and blanks dropped.
	TextResult ctcDecode(const float* probs, int T, int C, const std::vector<std::string>& chars);
}
