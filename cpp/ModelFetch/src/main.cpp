// modelfetch: downloads one model's files from models/manifest.json (docs/TODO-model-downloads.md).
//
//   modelfetch.exe --models <dir> --model <id> [--manifest <file>] [--status <file.json>] [--accept] [--check]
//
// Runs as its own process (TouchDesigner starts it, never a thread inside TD): streams each file to
// <file>.part with HTTP Range resume, checks the SHA-256, then renames. Files already present are skipped.
// While it works it keeps --status up to date (state: queued | downloading | verifying | ready | needs_accept
// | error, bytes, total, file, error) so a tox can poll it. Exit code: 0 ready, 1 error, 2 license not accepted,
// 3 another modelfetch already runs this model. --check only reports what is missing (state ready or missing).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#include <winhttp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "bcrypt.lib")

namespace {

// ---------------------------------------------------------------- strings

std::wstring wide(const std::string& s) {
	if (s.empty()) return L"";
	int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
	std::wstring w(n, 0);
	MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
	return w;
}

std::string narrow(const std::wstring& w) {
	if (w.empty()) return "";
	int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
	std::string s(n, 0);
	WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
	return s;
}

// ---------------------------------------------------------------- JSON (just enough for the manifest)

struct Json {
	enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
	double num = 0;
	bool boolean = false;
	std::string str;
	std::vector<Json> arr;
	std::vector<std::pair<std::string, Json>> obj;

	const Json* get(const std::string& key) const {
		for (auto& kv : obj)
			if (kv.first == key) return &kv.second;
		return nullptr;
	}
	std::string text(const std::string& key, const std::string& fallback = "") const {
		const Json* v = get(key);
		return v && v->type == Str ? v->str : fallback;
	}
};

class JsonParser {
public:
	explicit JsonParser(const std::string& s) : s_(s) {}
	bool parse(Json& out) {
		try {
			out = value();
			skip();
			return p_ == s_.size();
		} catch (...) {
			return false;
		}
	}

private:
	const std::string& s_;
	size_t p_ = 0;

	void skip() {
		while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
	}
	char peek() {
		skip();
		if (p_ >= s_.size()) throw 1;
		return s_[p_];
	}
	void expect(char c) {
		if (peek() != c) throw 1;
		++p_;
	}
	std::string string() {
		expect('"');
		std::string out;
		while (p_ < s_.size() && s_[p_] != '"') {
			char c = s_[p_++];
			if (c != '\\') {
				out += c;
				continue;
			}
			if (p_ >= s_.size()) throw 1;
			char e = s_[p_++];
			switch (e) {
				case 'n': out += '\n'; break;
				case 't': out += '\t'; break;
				case 'r': out += '\r'; break;
				case 'b': out += '\b'; break;
				case 'f': out += '\f'; break;
				case 'u': {
					if (p_ + 4 > s_.size()) throw 1;
					unsigned cp = (unsigned)std::strtoul(s_.substr(p_, 4).c_str(), nullptr, 16);
					p_ += 4;
					if (cp < 0x80) out += (char)cp;
					else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
					else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
					break;
				}
				default: out += e;
			}
		}
		if (p_ >= s_.size()) throw 1;
		++p_;
		return out;
	}
	Json value() {
		Json j;
		char c = peek();
		if (c == '{') {
			++p_;
			j.type = Json::Obj;
			if (peek() == '}') { ++p_; return j; }
			for (;;) {
				std::string key = string();
				expect(':');
				j.obj.emplace_back(key, value());
				if (peek() == ',') { ++p_; continue; }
				expect('}');
				return j;
			}
		}
		if (c == '[') {
			++p_;
			j.type = Json::Arr;
			if (peek() == ']') { ++p_; return j; }
			for (;;) {
				j.arr.push_back(value());
				if (peek() == ',') { ++p_; continue; }
				expect(']');
				return j;
			}
		}
		if (c == '"') { j.type = Json::Str; j.str = string(); return j; }
		if (s_.compare(p_, 4, "true") == 0) { p_ += 4; j.type = Json::Bool; j.boolean = true; return j; }
		if (s_.compare(p_, 5, "false") == 0) { p_ += 5; j.type = Json::Bool; return j; }
		if (s_.compare(p_, 4, "null") == 0) { p_ += 4; return j; }
		char* end = nullptr;
		j.num = std::strtod(s_.c_str() + p_, &end);
		if (end == s_.c_str() + p_) throw 1;
		p_ = (size_t)(end - s_.c_str());
		j.type = Json::Num;
		return j;
	}
};

std::string quote(const std::string& s) {
	std::string out = "\"";
	for (unsigned char c : s) {
		if (c == '"' || c == '\\') { out += '\\'; out += (char)c; }
		else if (c == '\n') out += "\\n";
		else if (c == '\r') out += "\\r";
		else if (c == '\t') out += "\\t";
		else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
		else out += (char)c;
	}
	return out + "\"";
}

// ---------------------------------------------------------------- files

bool readFile(const std::wstring& path, std::string& out) {
	FILE* f = nullptr;
	if (_wfopen_s(&f, path.c_str(), L"rb") != 0 || !f) return false;
	char buf[65536];
	size_t n;
	while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
	std::fclose(f);
	return true;
}

long long fileSize(const std::wstring& path) {
	WIN32_FILE_ATTRIBUTE_DATA a;
	if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &a)) return -1;
	return ((long long)a.nFileSizeHigh << 32) | a.nFileSizeLow;
}

void makeDirs(std::wstring dir) {
	for (size_t i = 0; i < dir.size(); ++i)
		if ((dir[i] == L'\\' || dir[i] == L'/') && i > 2) {
			std::wstring part = dir.substr(0, i);
			CreateDirectoryW(part.c_str(), nullptr);
		}
	CreateDirectoryW(dir.c_str(), nullptr);
}

std::wstring parentDir(const std::wstring& path) {
	size_t i = path.find_last_of(L"\\/");
	return i == std::wstring::npos ? L"" : path.substr(0, i);
}

std::wstring joinPath(const std::wstring& dir, const std::string& rel) {
	std::wstring p = dir;
	if (!p.empty() && p.back() != L'\\' && p.back() != L'/') p += L'\\';
	std::wstring r = wide(rel);
	std::replace(r.begin(), r.end(), L'/', L'\\');
	return p + r;
}

// ---------------------------------------------------------------- status file

struct Status {
	std::wstring path;
	std::string model, state = "queued", file, error;
	long long bytes = 0, total = 0;
	int fileIndex = 0, files = 0;
	std::chrono::steady_clock::time_point last{};

	void write(bool force = true) {
		if (path.empty()) return;
		auto now = std::chrono::steady_clock::now();
		if (!force && std::chrono::duration<double>(now - last).count() < 0.25) return;
		last = now;
		std::string j = "{\"model\":" + quote(model) + ",\"state\":" + quote(state) + ",\"file\":" + quote(file) +
			",\"file_index\":" + std::to_string(fileIndex) + ",\"files\":" + std::to_string(files) +
			",\"bytes\":" + std::to_string(bytes) + ",\"total\":" + std::to_string(total) + ",\"error\":" + quote(error) +
			",\"pid\":" + std::to_string(GetCurrentProcessId()) + "}\n";
		std::wstring tmp = path + L".tmp";
		FILE* f = nullptr;
		if (_wfopen_s(&f, tmp.c_str(), L"wb") != 0 || !f) return;
		std::fwrite(j.data(), 1, j.size(), f);
		std::fclose(f);
		MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
	}
};

// ---------------------------------------------------------------- SHA-256

class Sha256 {
public:
	Sha256() {
		ok_ = BCryptOpenAlgorithmProvider(&alg_, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 &&
			BCryptCreateHash(alg_, &hash_, nullptr, 0, nullptr, 0, 0) == 0;
	}
	~Sha256() {
		if (hash_) BCryptDestroyHash(hash_);
		if (alg_) BCryptCloseAlgorithmProvider(alg_, 0);
	}
	void add(const void* data, size_t n) {
		if (ok_ && n) BCryptHashData(hash_, (PUCHAR)data, (ULONG)n, 0);
	}
	std::string hex() {
		unsigned char d[32] = {};
		if (ok_) BCryptFinishHash(hash_, d, 32, 0);
		static const char* digits = "0123456789abcdef";
		std::string s;
		for (unsigned char b : d) { s += digits[b >> 4]; s += digits[b & 15]; }
		return s;
	}

private:
	BCRYPT_ALG_HANDLE alg_ = nullptr;
	BCRYPT_HASH_HANDLE hash_ = nullptr;
	bool ok_ = false;
};

bool hashFile(const std::wstring& path, Status& st, std::string& out) {
	FILE* f = nullptr;
	if (_wfopen_s(&f, path.c_str(), L"rb") != 0 || !f) return false;
	Sha256 h;
	std::vector<char> buf(1 << 20);
	size_t n;
	while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
		h.add(buf.data(), n);
		st.write(false);
	}
	std::fclose(f);
	out = h.hex();
	return true;
}

// ---------------------------------------------------------------- HTTP

struct Handle {
	HINTERNET h = nullptr;
	explicit Handle(HINTERNET v = nullptr) : h(v) {}
	~Handle() { if (h) WinHttpCloseHandle(h); }
	Handle(const Handle&) = delete;
	Handle& operator=(const Handle&) = delete;
};

// Appends url's body to `part` (resuming at its current size). Returns "" on success, else the error.
// bytesBefore: what the model's earlier files already hold (for the overall progress).
std::string download(const std::string& url, const std::wstring& part, long long expected, Status& st, long long bytesBefore) {
	long long have = std::max(0LL, fileSize(part));
	if (expected > 0 && have > expected) { DeleteFileW(part.c_str()); have = 0; }
	if (expected > 0 && have == expected) return "";

	std::wstring wurl = wide(url);
	URL_COMPONENTS uc = {};
	uc.dwStructSize = sizeof uc;
	uc.dwSchemeLength = uc.dwHostNameLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = (DWORD)-1;
	if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc)) return "bad url: " + url;
	std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
	std::wstring path(uc.lpszUrlPath, uc.dwUrlPathLength + uc.dwExtraInfoLength);

	Handle session(WinHttpOpen(L"td-native-inference-modelfetch/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, nullptr, nullptr, 0));
	if (!session.h) return "WinHttpOpen failed";
	WinHttpSetTimeouts(session.h, 15000, 15000, 30000, 60000);
	Handle conn(WinHttpConnect(session.h, host.c_str(), uc.nPort, 0));
	if (!conn.h) return "connect failed: " + narrow(host);
	DWORD flags = uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0;
	Handle req(WinHttpOpenRequest(conn.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
	if (!req.h) return "request failed";
	if (have > 0) {
		std::wstring range = L"Range: bytes=" + std::to_wstring(have) + L"-";
		WinHttpAddRequestHeaders(req.h, range.c_str(), (DWORD)-1, WINHTTP_ADDREQ_FLAG_ADD);
	}
	if (!WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !WinHttpReceiveResponse(req.h, nullptr))
		return "no response (error " + std::to_string(GetLastError()) + ")";
	DWORD code = 0, len = sizeof code;
	WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &code, &len, WINHTTP_NO_HEADER_INDEX);
	if (code == 416) {	// the part is past the end: start over
		DeleteFileW(part.c_str());
		return "range not satisfiable; restarting";
	}
	if (code != 200 && code != 206) return "HTTP " + std::to_string(code);
	if (code == 200 && have > 0) {	// the server ignored the Range: the whole file comes again
		DeleteFileW(part.c_str());
		have = 0;
	}

	FILE* f = nullptr;
	if (_wfopen_s(&f, part.c_str(), have > 0 ? L"ab" : L"wb") != 0 || !f) return "cannot write " + narrow(part);
	std::vector<char> buf(256 * 1024);
	long long done = have;
	for (;;) {
		DWORD got = 0;
		if (!WinHttpReadData(req.h, buf.data(), (DWORD)buf.size(), &got)) {
			std::fclose(f);
			return "download interrupted (error " + std::to_string(GetLastError()) + ")";
		}
		if (got == 0) break;
		if (std::fwrite(buf.data(), 1, got, f) != got) {
			std::fclose(f);
			return "disk write failed (full?)";
		}
		done += got;
		st.bytes = bytesBefore + done;
		st.write(false);
	}
	std::fclose(f);
	if (expected > 0 && done != expected) return "incomplete (" + std::to_string(done) + " of " + std::to_string(expected) + " bytes)";
	return "";
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
	std::wstring models, manifestPath, statusPath;
	std::string id;
	bool accept = false, check = false, background = false;
	for (int i = 1; i < argc; ++i) {
		std::wstring a = argv[i];
		auto next = [&]() { return i + 1 < argc ? std::wstring(argv[++i]) : std::wstring(); };
		if (a == L"--models") models = next();
		else if (a == L"--manifest") manifestPath = next();
		else if (a == L"--model") id = narrow(next());
		else if (a == L"--status") statusPath = next();
		else if (a == L"--accept") accept = true;
		else if (a == L"--check") check = true;
		else if (a == L"--background") background = true;
	}
	// Below-normal CPU priority: a multi-GB download and its hash shouldn't compete with TouchDesigner's frames.
	// (Windows' background mode also lowers disk priority, which made a 280 MB download 30x slower, so it is opt-in: --background.)
	SetPriorityClass(GetCurrentProcess(), background ? PROCESS_MODE_BACKGROUND_BEGIN : BELOW_NORMAL_PRIORITY_CLASS);
	Status st;
	st.path = statusPath;
	st.model = id;
	if (models.empty() || id.empty()) {
		std::fprintf(stderr, "usage: modelfetch --models <dir> --model <id> [--manifest <file>] [--status <file>] [--accept] [--check]\n");
		return 1;
	}
	if (manifestPath.empty()) manifestPath = joinPath(models, "manifest.json");

	auto fail = [&](const std::string& why, int code = 1) {
		st.state = code == 2 ? "needs_accept" : "error";
		st.error = why;
		st.write();
		std::fprintf(stderr, "[modelfetch] %s\n", why.c_str());
		return code;
	};

	std::string text;
	Json manifest;
	if (!readFile(manifestPath, text)) return fail("cannot read " + narrow(manifestPath));
	if (!JsonParser(text).parse(manifest)) return fail("manifest.json is not valid JSON");
	const Json* list = manifest.get("models");
	const Json* model = nullptr;
	if (list)
		for (auto& m : list->arr)
			if (m.text("id") == id) model = &m;
	if (!model) return fail("model '" + id + "' is not in the manifest");

	struct File { std::string path, url, sha; long long size; };
	std::vector<File> missing;
	long long total = 0;
	const Json* files = model->get("files");
	int fileCount = files ? (int)files->arr.size() : 0;
	if (files)
		for (auto& f : files->arr) {
			File d{f.text("path"), f.text("url"), f.text("sha256"), (long long)(f.get("size") ? f.get("size")->num : 0)};
			total += d.size;
			if (fileSize(joinPath(models, d.path)) < 0) missing.push_back(d);
		}
	st.files = fileCount;
	st.total = total;
	if (missing.empty()) {
		st.state = "ready";
		st.bytes = total;
		st.write();
		return 0;
	}
	long long have = total;
	for (auto& d : missing) have -= d.size;
	st.bytes = have;
	if (check) {
		st.state = "missing";
		st.write();
		return 1;
	}

	const Json* acc = model->get("accept");
	if (acc && !accept) {
		st.state = "needs_accept";
		st.write();
		return 2;
	}

	HANDLE lock = CreateMutexW(nullptr, FALSE, (L"Local\\td-native-inference-modelfetch-" + wide(id)).c_str());
	if (lock && GetLastError() == ERROR_ALREADY_EXISTS) return 3;

	st.state = "downloading";
	st.write();
	long long before = have;
	int index = fileCount - (int)missing.size();
	for (auto& d : missing) {
		st.file = d.path;
		st.fileIndex = ++index;
		std::wstring dest = joinPath(models, d.path), part = dest + L".part";
		makeDirs(parentDir(dest));
		std::string err;
		for (int attempt = 0; attempt < 4; ++attempt) {
			st.state = "downloading";
			st.write();
			err = download(d.url, part, d.size, st, before);
			if (err.empty()) break;
			std::fprintf(stderr, "[modelfetch] %s: %s (attempt %d)\n", d.path.c_str(), err.c_str(), attempt + 1);
			Sleep(1500 * (attempt + 1));
		}
		if (!err.empty()) return fail(d.path + ": " + err);
		st.state = "verifying";
		st.write();
		std::string got;
		if (!hashFile(part, st, got)) return fail("cannot read " + narrow(part));
		if (!d.sha.empty() && got != d.sha) {
			DeleteFileW(part.c_str());
			return fail(d.path + ": checksum mismatch (got " + got + "); nothing was installed, try again");
		}
		if (!MoveFileExW(part.c_str(), dest.c_str(), MOVEFILE_REPLACE_EXISTING)) return fail("cannot move " + narrow(part) + " into place");
		before += d.size;
		st.bytes = before;
		st.write();
	}
	st.state = "ready";
	st.file = "";
	st.bytes = total;
	st.write();
	return 0;
}
