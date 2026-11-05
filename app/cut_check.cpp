// cut_check.cpp: cut.h as a DLL for cut_check.py (ctypes).   cl /nologo /O2 /EHsc /LD app\cut_check.cpp /Feout\cut_check.dll
#include "cut.h"

extern "C" {
__declspec(dllexport) void* cut_create() { return new CutDetector; }
__declspec(dllexport) int cut_step(void* c, const float* t0, const float* t1) { return ((CutDetector*)c)->step(t0, t1); }
__declspec(dllexport) void cut_destroy(void* c) { delete (CutDetector*)c; }
}
