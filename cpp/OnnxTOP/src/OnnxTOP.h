// OnnxTOP -- CUDA-mode CPlusPlus TOP that runs ONNX models fully on the GPU.
//
//   input TOP (cudaArray) -> CUDA letterbox/normalize -> ORT (TensorRT EP, CUDA EP fallback,
//   IoBinding on device memory) -> CUDA postprocess -> output TOP (cudaArray)
//
// Detections go out through the Info DAT/CHOP; only the small detection tensor ever touches
// the CPU. See docs/learnings/onnx-cpp-top.md for design notes and measured results.
#pragma once

#include "TOP_CPlusPlusBase.h"
#include "Kernels.h"
#include "OnnxEngine.h"
#include "YoloDecoder.h"
#include "Holistic.h"
#include "OcrRunner.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace TD;

class OnnxTOP : public TOP_CPlusPlusBase
{
public:
	OnnxTOP(const OP_NodeInfo* info, TOP_Context* context);
	~OnnxTOP() override;

	void		getGeneralInfo(TOP_GeneralInfo*, const OP_Inputs*, void*) override;
	void		execute(TOP_Output*, const OP_Inputs*, void*) override;

	int32_t		getNumInfoCHOPChans(void*) override;
	void		getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*) override;
	bool		getInfoDATSize(OP_InfoDATSize* infoSize, void*) override;
	void		getInfoDATEntries(int32_t index, int32_t nEntries, OP_InfoDATEntries* entries, void*) override;
	int			infoBaseCols() const;

	void		getWarningString(OP_String* warning, void*) override;
	void		getErrorString(OP_String* error, void*) override;
	void		getInfoPopupString(OP_String* info, void*) override;

	void		setupParameters(OP_ParameterManager* manager, void*) override;
	void		pulsePressed(const char* name, void*) override;

private:
	enum class LoadState { Idle, Loading, Ready, Failed };

	struct RawOptions
	{
		int		index = 0;
		bool	minMax = false;			// normalize by the (smoothed) per-frame value range
		bool	invert = false;			// ... and flip it (1 - v); needs minMax
		float	smoothing = 0.f;		// 0 = this frame's range only
		bool	mapToSource = true;		// output at the input's size, letterbox undone
		bool	mono = false;			// single-channel tensor -> Mono32Float output
	};

	// An extra model loaded (and upgraded to TensorRT) with the main one, e.g. Holistic's hand and face
	// models, OCR's recognizer; they land in myCompanions in the same order. Sizes / batch as in
	// EngineConfig (0 = fixed by the model).
	struct Companion
	{
		std::string	path;
		int			inputW = 0, inputH = 0, batch = 0;
		std::string	missing;	// the error when the file isn't there
		bool operator==(const Companion& o) const { return path == o.path && inputW == o.inputW && inputH == o.inputH && batch == o.batch; }
		bool operator!=(const Companion& o) const { return !(*this == o); }
	};
	// mayStart false (Active off): hand over a finished load, but never start one.
	void		manageLoading(const EngineConfig& desired, const std::vector<Companion>& companions, bool mayStart);
	bool		sameModelConfig(const EngineConfig& a, const EngineConfig& b);
	// Frees the model and its GPU memory (a load in progress is cancelled); the next cook with Active on
	// loads it again (a cached TensorRT engine takes seconds). Main thread.
	void		unloadModel();
	void		loadEngines(EngineConfig cfg, std::vector<Companion> companions);		// loader thread
	int			buildTrtEngine(const EngineConfig& cfg, bool background, std::string& message);
	bool		publishEngine(std::unique_ptr<OnnxEngine> engine, const std::string& warning,
					std::vector<std::unique_ptr<OnnxEngine>> companions = {});
	void		failLoad(const std::string& err);
	void		setLoadStatus(const std::string& s);
	void		setLoadWarning(const std::string& s);
	bool		runRaw(OnnxEngine& engine, const RawOptions& opt, const Letterbox& lb,
					cudaSurfaceObject_t outSurf, int outW, int outH);
	bool		runCrops(OnnxEngine& engine, int numCrops, bool softmax, std::string& err);

	TOP_Context*		myContext;
	cudaStream_t		myStream = nullptr;

	// Loader thread hands a finished engine to the main thread through myNextEngine.
	std::thread					myLoader;
	std::mutex					myLoadMutex;
	std::atomic<LoadState>		myLoadState{ LoadState::Idle };
	std::unique_ptr<OnnxEngine>	myNextEngine;
	std::string					myLoadError;
	std::string					myLoadStatus;	// shown as warning while Loading
	std::string					myLoadWarning;	// shown as warning once Ready
	std::atomic<bool>			myCancelLoad{ false };
	std::atomic<bool>			myResetState{ false };	// Reset State pulse: consumed by the next cook
	// Frame pair (two image inputs, e.g. optical flow): the engine whose first input holds the
	// previous frame, and whether it does yet.
	const OnnxEngine*			myPairEngine = nullptr;
	bool						myPairPrimed = false;
	void*						myPairIncoming = nullptr;	// each cook's frame, compared before the pair advances
	size_t						myPairIncomingBytes = 0;
	int*						myPairFlag = nullptr;
	// The time between the pair's two frames (seconds; 0 = not known yet): when each advance happened,
	// learned from the flag copied back asynchronously (read on a later cook, never waited for).
	// A ring of read-backs, so every cook's flag is read (one at a time missed advances whenever the
	// last copy hadn't landed yet, and an interval then spanned several).
	static constexpr int		kPairSlots = 8;
	int*						myPairFlagHost = nullptr;	// kPairSlots ints, pinned
	cudaEvent_t					myPairEvents[kPairSlots] = {};
	double						myPairSlotTime[kPairSlots] = {};
	int							myPairHead = 0, myPairCount = 0;	// oldest pending slot, pending slots
	double						myPairLastAdvance = -1.0;
	double						myPairInterval = 0.0;
	std::atomic<bool>			myUpgrading{ false };	// Auto: running on CUDA, TensorRT building
	std::atomic<int64_t>		myUpgradeStartMs{ 0 };	// steady clock, when that build started (trt_build_s)
	std::string					myStaticModelPath;		// last model probed as fixed-size (Dynamic Size ignored)
	EngineConfig				myRequestedConfig;
	bool						myHasRequested = false;
	bool						myForceReload = false;
	bool						myUnloaded = false;		// freed by unloadModel; not reloaded until Active is on
	bool						myIdle = false;			// Active has been off since myIdleSince
	std::chrono::steady_clock::time_point	myIdleSince;
	std::unique_ptr<OnnxEngine>	myEngine;		// main thread only
	std::vector<std::unique_ptr<OnnxEngine>>	myCompanions;		// main thread only
	std::vector<std::unique_ptr<OnnxEngine>>	myNextCompanions;	// with myNextEngine
	std::vector<Companion>		myRequestedCompanions;

	YoloDecoder					myYolo;
	bool						myYoloMode = false;	// whether myYolo's detections are current

	// Classify Crops mode: boxes parsed from the Crop DAT each frame, results per crop.
	struct CropResult
	{
		std::string			id;		// the Crop DAT's track_id / id cell
		int					cls = 0;
		float				conf = 0.f;
		std::vector<float>	probs;
	};
	static constexpr int		kMaxBatch = 64;
	std::vector<CropBox>		myCropBoxes;
	std::vector<float>			myCamHost;		// camera_to_image staging (Landmark Crops)
	std::vector<std::string>	myCropIds;
	CropBox*					myDevCropBoxes = nullptr;	// kMaxBatch
	float*						myHostLogits = nullptr;		// pinned
	size_t						myHostLogitsBytes = 0;
	std::vector<CropResult>		myCrops;
	std::vector<std::string>	myClassNames;
	int							myCropClasses = 0;
	bool						myCropMode = false;	// whether myCrops is what the Info DAT shows
	// OCR mode: the detector (myEngine) plus myCompanions[0], the recognizer.
	OcrRunner					myOcr;
	bool						myOcrMode = false;	// whether the Info DAT shows myOcr's lines
	std::vector<std::string>	myOcrChars;			// the dictionary: blank, its lines, space
	std::string					myOcrDictKey;		// path + size + mtime it was read from
	std::string					myOcrDictError;
	int							myOcrSrcW = 0, myOcrSrcH = 0;	// the frame the lines are from (for UV)
	void		loadOcrDictionary(const char* resolved, const char* raw);	// when the file changed
	int64_t						myCropCounter = 0;	// Classify Interval phase

	// Landmark Crops mode: per ROI, the small outputs (<= kLandmarkMaxValues per crop) flattened in
	// output order; myLmOutputs lists (output index, values per crop) for the Info DAT header.
	struct LandmarkRow
	{
		std::string				id;
		std::array<float, 5>	roi = {};	// roi_x, roi_y, roi_w, roi_h, roi_angle as given
		std::vector<float>		values;
		std::string				frame;		// the Crop DAT's `frame`
	};
	std::vector<std::array<float, 5>>		myRois;
	std::vector<LandmarkRow>				myLandmarks;
	std::vector<std::pair<int, int>>		myLmOutputs;
	bool									myLandmarkMode = false;
	bool		uploadCropCameras(OnnxEngine& engine, int start, int count, int srcW, int srcH, float fovDeg,
					std::string& err);
	bool		readLandmarks(OnnxEngine& engine, std::string& err);	// queue the outputs' copy to the host
	void		unpackLandmarks(OnnxEngine& engine, std::vector<LandmarkRow>& rows, int start, int count);
	// Landmark Crops with Wait for Result off, and the Crop DAT's optional `frame` column
	std::string								myRoiFrame, myLmLaunchedFrame;
	std::vector<std::array<float, 5>>		myLmLaunchedRois;
	std::vector<LandmarkRow>				myLmPublished;			// worker -> main, these under myHoloMutex
	std::string								myLmPublishedError;
	const OnnxEngine*						myLmPublishedEngine = nullptr;
	int64_t									myLmPublishedFrame = -1;
	double									myLmPublishedRunMs = 0.0;
	bool									myLmHasResult = false;
	int										myWorkerMode = -1;		// the mode at the last cook
	const OnnxEngine*						myLmEngine = nullptr;
	cudaEvent_t								myLmCopied = nullptr;	// outputs are on the host
	cudaEvent_t								myLmCropped = nullptr;	// the input is written (ioStream -> myStream)

	// Holistic mode: the pose model (myEngine) plus myCompanions = hand ROI refinement, hand
	// landmarks, face landmarks; MediaPipe's ROI logic and decoding in holistic::Tracker.
	struct HolisticOptions
	{
		int		maxPeople = 1;
		bool	hands = true;
		bool	face = true;
	};
	// One pass of the chain on `inSurf` (person boxes from the detector); `sheet` gets every crop it
	// ran. timed: record infer_ms with the run events (synchronous mode only).
	bool		runHolistic(cudaSurfaceObject_t inSurf, TexFormat fmt, int srcW, int srcH, const HolisticOptions& opt,
					const std::vector<CropBox>& personBoxes, const std::vector<std::string>& personIds, bool timed,
					std::vector<CropBox>& sheet, std::string& err);
	void		drawHolisticSheet(cudaSurfaceObject_t inSurf, TexFormat fmt, int srcW, int srcH, const std::vector<CropBox>& sheet,
					cudaSurfaceObject_t outSurf, int outW, int outH, cudaStream_t stream);
	holistic::Tracker			myHolistic;
	bool						myHolisticMode = false;	// whether the Info DAT shows myHoloShown
	std::vector<holistic::Person>	myHoloShown;		// the people the Info DAT shows (main thread)

	// Background Holistic (Wait for Result off): a worker thread runs the chain on a copy of the frame
	// (myHoloFrame) on myStream, while the cook's own work goes on myIoStream and never waits for it.
	// While the worker runs, only it touches the engines, myHolistic, myHostStage and myDevCropBoxes.
	struct HoloJob
	{
		std::vector<CropBox>		boxes;
		std::vector<std::string>	ids;
		HolisticOptions				opt;
		TexFormat					fmt = TexFormat::Unsupported;
		int							w = 0, h = 0;
		int64_t						frame = -1;
		OnnxEngine*					landmarks = nullptr;	// set: a Landmark Crops run, its input already written
		std::vector<LandmarkRow>	rows;
	};
	void		holisticWorker();
	void		waitHolisticIdle();		// main thread: before touching anything the worker uses
	void		stopHolisticWorker();
	std::thread					myHoloThread;
	std::mutex					myHoloMutex;
	std::condition_variable		myHoloCv;
	bool						myHoloQuit = false, myHoloHasJob = false, myHoloHasResult = false;
	std::atomic<bool>			myHoloBusy{ false };
	HoloJob						myHoloJob;
	cudaArray_t					myHoloFrame = nullptr;
	cudaChannelFormatDesc		myHoloFrameDesc = {};
	size_t						myHoloFrameW = 0, myHoloFrameH = 0;
	cudaStream_t				myIoStream = nullptr;
	cudaEvent_t					myHoloCopied = nullptr;	// the frame copy is done (worker waits on it)
	std::vector<holistic::Person>	myHoloPublished;	// worker -> main, under myHoloMutex
	std::vector<CropBox>		myHoloPublishedSheet, myHoloSheet;
	std::string					myHoloPublishedError;
	int64_t						myHoloPublishedFrame = -1;
	std::atomic<double>			myHoloMs{ 0.0 };
	int64_t						myHoloDropped = 0;
	float*						myHostStage = nullptr;	// pinned: model outputs read back per crop
	size_t						myHostStageBytes = 0;
	CropBox*					myDevSheetBoxes = nullptr;	// kMaxBatch: every crop of the frame, for the debug sheet
	int							myHolisticCrops = 0;	// crops run this frame (debug sheet cells)

	TensorRange*				myRawRange = nullptr;	// device; Raw mode min/max normalization
	bool						myRawRangeReset = true;	// forget the smoothed range (new engine/output)
	int							myRawRangeIndex = -1;

	std::string					myError;
	std::string					myWarning;
	std::string					myModelHint;	// where a missing model was looked for
	int							myModelW = 0, myModelH = 0;
	double						myInferMs = 0.0;
	double						myRunMs = 0.0;		// CPU time spent in OnnxEngine::run (the launch)
	double						myExecuteMs = 0.0;
	double						myDecodeMs = 0.0;	// reading back and decoding the outputs (incl. waiting for the GPU)
	double						myAvgMs[4] = {-1.0, -1.0, -1.0, -1.0};	// infer, execute, run, decode
	int64_t						myExecuteCount = 0;

	// Wait for Result off: this cook queues the inference without waiting for it, and the next
	// cook decodes its outputs (the decoders read the engine's output buffers, untouched until the
	// next run is queued after them on myStream). myRunStart/myRunDone time it on the GPU.
	struct PendingRun
	{
		bool						active = false;
		const OnnxEngine*			engine = nullptr;	// dropped if the engine was swapped meanwhile
		int							mode = 0;
		Letterbox					lb = {};
		int							crops = 0;			// Classify Crops: crops in the batch
		std::vector<std::string>	cropIds;
		int64_t						frame = -1;			// the input's totalCooks
	};
	PendingRun					myPending;
	cudaEvent_t					myRunStart = nullptr, myRunDone = nullptr;
	std::atomic<bool>			myRunRecorded{ false };	// the events hold a run
	bool						myWaitResult = true;
	int64_t						myLaunchedFrame = -1;	// the input's totalCooks at the last run
	void						readInferMs();			// infer_ms from the events, once they're done
	int64_t						myInputFrame = -1;		// the input's totalCooks this cook
	int64_t						myResultFrame = -1;		// ... and that of the frame the results are from

	// Info DAT header row, rebuilt only when its layout changes.
	std::vector<std::string>	myHeader;
	std::string					myHeaderKey;
	void						headerRow(int cols);
};
