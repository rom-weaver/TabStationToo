// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// The VU arithmetic that the VU JIT (VU1JitEmit.cpp) and the EE JIT's COP2 runs (EEJit.cpp) both generate.

#pragma once

#include "common/Pcsx2Types.h"
#include "wasm/WasmEmitter.h"

namespace WasmJit
{
	inline void VuSplat(Function& f, u32 v) { f.v128_pooled_i32x4(v, v, v, v); }

	// Makes the lanes of exponent 255 on the stack the largest number of their sign, by integer compares of the bits.
	// As signed integers, only the positive ones are above 0x7f7fffff. As unsigned ones, only the negative ones are
	// above 0xff7fffff.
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

	// Per lane of the raw result in v128 local r, a byte each for zero (exponent 0), sign, underflow (exponent 0,
	// mantissa not 0) and overflow (exponent 255), as VU_MAC_UPDATE (VUflags.cpp) tells them. Leaves the bytes on the
	// stack: zero xyzw, sign xyzw, underflow xyzw, overflow xyzw. `abs` and `zero`: v128 locals to use.
	inline void VuFlagBytes(Function& f, u32 r, u32 abs, u32 zero)
	{
		f.local_get(r);
		VuSplat(f, 0x7fffffffu);
		f.simd(Simd::V128And);
		f.local_tee(abs);
		VuSplat(f, 0x00800000u);
		f.simd(Simd::I32x4LtS);
		f.local_tee(zero);
		f.local_get(r);
		f.i32_const(31);
		f.simd(Simd::I32x4ShrS);
		f.simd(Simd::I16x8NarrowI32x4S);
		f.local_get(zero);
		f.local_get(abs);
		VuSplat(f, 0);
		f.simd(Simd::I32x4Ne);
		f.simd(Simd::V128And);
		f.local_get(abs);
		VuSplat(f, 0x7f7fffffu);
		f.simd(Simd::I32x4GtS);
		f.simd(Simd::I16x8NarrowI32x4S);
		f.simd(Simd::I8x16NarrowI16x8S);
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
