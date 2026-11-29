// OCR mode (PaddleOCR PP-OCR): after the detector has run on the letterboxed frame, read its
// probability map back, find the text boxes (TextOcr's DB post-processing), crop each one from the
// source texture (rotated, at the recognizer's height, padded on the right) and recognize them in
// batches. Shared by the TOP and onnxtop_tool --ocr; no TouchDesigner dependencies.
#pragma once
#include "Kernels.h"
#include "OnnxEngine.h"
#include "TextOcr.h"

#include <string>
#include <vector>

struct OcrOptions
{
	ocr::DbOptions	db;
	int				maxLines = 64;
	float			minConf = 0.f;	// drop lines read with a lower mean character probability
};

struct OcrLine
{
	std::string	text;
	float		conf = 0.f;			// recognizer: mean probability of the kept characters
	float		boxScore = 0.f;		// detector: mean text probability inside the box
	float		pts[8] = {};		// corners tl, tr, br, bl in source px, top-down
	float		angle = 0.f;		// reading direction, radians (top-down: positive is clockwise on screen)
};

class OcrRunner
{
public:
	~OcrRunner();
	// det has run (synchronously) on the frame letterboxed by lb. rec's input is [B, 3, H, W] (B crops
	// per run), its output [B, T, chars.size()] softmax scores. src is the source texture (TD rows
	// bottom-up). Synchronous: the lines are ready when it returns.
	bool run(const OnnxEngine& det, const Letterbox& lb, OnnxEngine& rec, const std::vector<std::string>& chars,
		cudaSurfaceObject_t src, TexFormat fmt, int srcW, int srcH, const OcrOptions& opt, cudaStream_t stream,
		std::string& err);

	const std::vector<OcrLine>&	lines() const { return myLines; }
	const std::vector<CropBox>&	crops() const { return myCrops; }	// the last run's, one per line before minConf
	const CropBox*				deviceCrops() const { return myDevCrops; }
	double						postMs() const { return myPostMs; }	// map read-back + boxes
	double						recMs() const { return myRecMs; }	// crops + recognizer runs + decode

private:
	bool readFloats(const TensorSlot& s, size_t count, std::vector<float>& out, cudaStream_t stream, std::string& err);

	std::vector<OcrLine>	myLines;
	std::vector<CropBox>	myCrops;
	CropBox*				myDevCrops = nullptr;
	int						myDevCropsCap = 0;
	void*					myHost = nullptr;	// pinned read-back buffer
	size_t					myHostBytes = 0;
	std::vector<float>		myMap, myScores;
	double					myPostMs = 0.0, myRecMs = 0.0;
};
