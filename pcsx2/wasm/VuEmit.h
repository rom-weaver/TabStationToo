// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// The VU arithmetic that the VU JIT (VU1JitEmit.cpp) and the EE JIT's COP2 runs (EEJit.cpp) both generate.

#pragma once

#include "common/Pcsx2Types.h"
#include "wasm/WasmEmitter.h"

namespace WasmJit
{
	inline void VuSplat(Function& f, u32 v) { f.v128_pooled_i32x4(v, v, v, v); }

	// The lanes on the stack with exponent 255 made the largest number of their sign, by integer compares on the
	// sign-magnitude bits: as signed numbers, only the positive ones of exponent 255 are above 0x7f7fffff; as
	// unsigned ones, only the negative ones are above 0xff7fffff.
	inline void VuSaturate(Function& f)
	{
		VuSplat(f, 0x7f7fffffu);
		f.simd(Simd::I32x4MinS);
		VuSplat(f, 0xff7fffffu);
		f.simd(Simd::I32x4MinU);
	}

	// vuDouble() (VUops.cpp) of the lanes on the stack with the overflow clamp on, and VU_MAC_UPDATE's result
	// (VUflags.cpp): exponent 0 gives the signed zero, exponent 255 the signed maximum. `tmp`: a v128 local to use.
	inline void VuClamp(Function& f, u32 tmp)
	{
		f.local_tee(tmp);
		VuSaturate(f);
		// exponent 0: only the sign stays
		f.local_get(tmp);
		VuSplat(f, 0x7fffffffu);
		f.simd(Simd::V128And);
		VuSplat(f, 0x007fffffu);
		f.simd(Simd::I32x4GtS);
		VuSplat(f, 0x80000000u);
		f.simd(Simd::V128Or);
		f.simd(Simd::V128And);
	}

	// `op` of v128 locals a and b.
	inline void VuBoth(Function& f, u32 a, u32 b, Simd op)
	{
		f.local_get(a);
		f.local_get(b);
		f.simd(op);
	}

	// fp_max() or fp_min() (VUops.cpp) of v128 locals a and b: signed compares of the bits, reversed when both
	// numbers are negative. Where they never both are, I32x4MaxS or I32x4MinS alone is the same.
	inline void VuMinMax(Function& f, u32 a, u32 b, bool max)
	{
		// both negative ? (max ? min_s : max_s) : (max ? max_s : min_s)
		VuBoth(f, a, b, max ? Simd::I32x4MinS : Simd::I32x4MaxS);
		VuBoth(f, a, b, max ? Simd::I32x4MaxS : Simd::I32x4MinS);
		VuBoth(f, a, b, Simd::V128And);
		f.i32_const(31);
		f.simd(Simd::I32x4ShrS);
		f.simd(Simd::V128Bitselect);
	}
} // namespace WasmJit
