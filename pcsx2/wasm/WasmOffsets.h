// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Rewrites the memory accesses of a generated function for JavaScriptCore (Safari, and every browser on iOS).
//
// Generated code reaches the emulator's state at constant addresses, as `i32.const 0; i32.load offset=<address>`, and
// tables as `<index>; i32.load offset=<table>`. The state is far above 8 MB. JavaScriptCore covers a memory with 4 GB
// of address space and 8 MB after it (Options::wasmFastMemoryRedzonePages), so that an access whose offset is below
// 8 MB needs no bounds check, and checks every other one explicitly: 4 to 6 machine instructions each, in blocks that are
// mostly such accesses. With the address in the pointer (`i32.const <address>; i32.load`) nothing is checked. V8 and
// SpiderMonkey drop the check either way. C++ code is not affected: wasm-opt folds constant addresses like this.
//
// The pass follows the operand stack to find what pushed each access's pointer. It only knows the instructions the
// JITs emit (WasmEmitter.h) and leaves a function alone when it meets another one.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace WasmJit
{
	class OffsetFolder
	{
	public:
		struct Arity
		{
			uint32_t params, results;
		};

		// Accesses with an offset from here on are rewritten: the widest one below it ends inside the 8 MB.
		static constexpr uint32_t kFirstOffset = (8u << 20) - 16;

		// types: by type index. funcs: the type of each function by index, imports first.
		OffsetFolder(const std::vector<Arity>& types, const std::vector<uint32_t>& funcs)
			: m_types(types)
			, m_funcs(funcs)
		{
		}

		// body: a function body as in the code section, after its size. hints: offsets in it, kept up to date. Returns
		// false, with body unchanged, for code it does not know.
		bool Run(std::vector<uint8_t>& body, std::vector<std::pair<uint32_t, uint8_t>>& hints)
		{
			m_p = body.data();
			m_size = body.size();
			m_at = 0;
			m_ok = true;
			m_stack.clear();
			m_frames.clear();
			m_edits.clear();
			for (uint64_t n = Uleb(); n && m_ok; n--)
			{
				Uleb();
				Skip(1);
			}
			m_frames.push_back({0, 0});
			while (m_ok && !m_frames.empty())
				Instruction();
			if (!m_ok || m_at != m_size)
				return false;
			if (!m_edits.empty())
				Apply(body, hints);
			return true;
		}

	private:
		struct Operand
		{
			uint32_t end = 0; // where the code that pushes it ends; 0: unknown
			uint32_t const_at = 0; // the operand of the i32.const that pushes it; 0: something else
			uint32_t value = 0;
		};
		struct Frame
		{
			size_t height;
			uint32_t results;
		};
		// Replaces [at, at + removed) by an optional i32.const opcode, a constant and an optional i32.add.
		struct Edit
		{
			enum Kind : uint8_t
			{
				Constant, // the operand of an i32.const
				Offset, // an access's offset: 0
				Add, // i32.const value; i32.add
			} kind;
			uint32_t at, removed, value;
		};

		uint8_t Byte()
		{
			if (m_at >= m_size)
			{
				m_ok = false;
				return 0;
			}
			return m_p[m_at++];
		}
		void Skip(size_t n)
		{
			m_at += n;
			if (m_at > m_size)
				m_ok = false;
		}
		uint64_t Uleb()
		{
			uint64_t v = 0;
			for (uint32_t shift = 0; shift < 64; shift += 7)
			{
				const uint8_t b = Byte();
				v |= static_cast<uint64_t>(b & 0x7f) << shift;
				if (!(b & 0x80))
					return v;
			}
			m_ok = false;
			return 0;
		}
		int64_t Sleb()
		{
			uint64_t v = 0;
			for (uint32_t shift = 0; shift < 64;)
			{
				const uint8_t b = Byte();
				v |= static_cast<uint64_t>(b & 0x7f) << shift;
				shift += 7;
				if (!(b & 0x80))
					return static_cast<int64_t>((b & 0x40) && shift < 64 ? v | (~0ull << shift) : v);
			}
			m_ok = false;
			return 0;
		}

		Operand Pop()
		{
			// Nothing above the frame: code after a branch, whose operands do not exist.
			if (m_stack.size() <= m_frames.back().height)
				return {};
			const Operand o = m_stack.back();
			m_stack.pop_back();
			return o;
		}
		void Pop(uint32_t n)
		{
			while (n--)
				Pop();
		}
		void Push(uint32_t n = 1)
		{
			while (n--)
				m_stack.push_back({static_cast<uint32_t>(m_at)});
		}
		void Op(uint32_t pops, uint32_t pushes)
		{
			Pop(pops);
			Push(pushes);
		}
		void Unreachable() { m_stack.resize(std::min(m_stack.size(), m_frames.back().height)); }

		// An access whose pointer is under `above` other operands. `lane`: a lane index follows.
		void Access(uint32_t above, uint32_t pushes, bool lane = false)
		{
			Uleb(); // alignment
			const size_t offset_at = m_at;
			const uint64_t offset = Uleb();
			const size_t offset_end = m_at;
			if (lane)
				Skip(1);
			Pop(above);
			const Operand p = Pop();
			Push(pushes);
			if (offset < kFirstOffset || offset > ~0u || !p.end)
				return;
			const uint32_t add = static_cast<uint32_t>(offset);
			if (p.const_at)
			{
				if (p.value + add < add)
					return;
				m_edits.push_back({Edit::Constant, p.const_at, p.end - p.const_at, p.value + add});
			}
			else
				m_edits.push_back({Edit::Add, p.end, 0, add});
			m_edits.push_back({Edit::Offset, static_cast<uint32_t>(offset_at), static_cast<uint32_t>(offset_end - offset_at), 0});
		}

		void Begin()
		{
			const uint8_t type = Byte();
			if (type != 0x40 && type < 0x7b)
				m_ok = false; // a type index: blocks with parameters
			m_frames.push_back({m_stack.size(), type != 0x40});
		}

		void Call(uint32_t type)
		{
			if (type >= m_types.size())
				m_ok = false;
			else
				Op(m_types[type].params, m_types[type].results);
		}

		void Instruction()
		{
			const uint8_t op = Byte();
			if (op == 0x00 || op == 0x0f) // unreachable, return
				Unreachable();
			else if (op == 0x02 || op == 0x03) // block, loop
				Begin();
			else if (op == 0x04) // if
			{
				Pop();
				Begin();
			}
			else if (op == 0x05) // else
				Unreachable();
			else if (op == 0x0b) // end
			{
				const uint32_t results = m_frames.back().results;
				Unreachable();
				m_frames.pop_back();
				Push(results);
			}
			else if (op == 0x0c || op == 0x12) // br, return_call
			{
				Uleb();
				Unreachable();
			}
			else if (op == 0x0d) // br_if
			{
				Uleb();
				Pop();
			}
			else if (op == 0x0e) // br_table
			{
				for (uint64_t n = Uleb() + 1; n && m_ok; n--)
					Uleb();
				Unreachable();
			}
			else if (op == 0x10) // call
			{
				const uint64_t f = Uleb();
				Call(f < m_funcs.size() ? m_funcs[f] : ~0u);
			}
			else if (op == 0x11) // call_indirect
			{
				const uint64_t type = Uleb();
				Uleb();
				Pop();
				Call(static_cast<uint32_t>(type));
			}
			else if (op == 0x13) // return_call_indirect
			{
				Uleb();
				Uleb();
				Unreachable();
			}
			else if (op == 0x1a) // drop
				Pop();
			else if (op == 0x1b) // select
				Op(3, 1);
			else if (op >= 0x20 && op <= 0x22) // local.get, set, tee
			{
				Uleb();
				Op(op != 0x20, op != 0x21);
			}
			else if (op >= 0x28 && op <= 0x35) // loads
				Access(0, 1);
			else if (op >= 0x36 && op <= 0x3e) // stores
				Access(1, 0);
			else if (op == 0x41) // i32.const
			{
				const uint32_t at = static_cast<uint32_t>(m_at);
				const uint32_t value = static_cast<uint32_t>(Sleb());
				m_stack.push_back({static_cast<uint32_t>(m_at), at, value});
			}
			else if (op == 0x42) // i64.const
			{
				Sleb();
				Push();
			}
			else if (op == 0x43 || op == 0x44) // f32.const, f64.const
			{
				Skip(op == 0x43 ? 4 : 8);
				Push();
			}
			else if (op >= 0x45 && op <= 0xc4) // comparisons, arithmetic, conversions
			{
				const bool unary = op == 0x45 || op == 0x50 || (op >= 0x67 && op <= 0x69) || (op >= 0x79 && op <= 0x7b) ||
								   (op >= 0x8b && op <= 0x91) || (op >= 0x99 && op <= 0x9f) || op >= 0xa7;
				Op(unary ? 1 : 2, 1);
			}
			else if (op == 0xfd)
				SimdInstruction();
			else
				m_ok = false;
		}

		void SimdInstruction()
		{
			const uint64_t op = Uleb();
			if (op <= 0x0a || op == 0x5c || op == 0x5d) // loads
				Access(0, 1);
			else if (op == 0x0b) // v128.store
				Access(1, 0);
			else if (op == 0x0c || op == 0x0d) // v128.const, i8x16.shuffle
			{
				Skip(16);
				Op(op == 0x0c ? 0 : 2, 1);
			}
			else if (op >= 0x15 && op <= 0x22) // extract_lane, replace_lane
			{
				Skip(1);
				const bool replace = op == 0x17 || op == 0x1a || op == 0x1c || op == 0x1e || op == 0x20 || op == 0x22;
				Op(replace ? 2 : 1, 1);
			}
			else if (op == 0x52) // v128.bitselect
				Op(3, 1);
			else if (op >= 0x54 && op <= 0x57) // load_lane
				Access(1, 1, true);
			else if (op >= 0x58 && op <= 0x5b) // store_lane
				Access(1, 0, true);
			else if (op <= 0xff)
			{
				static constexpr uint8_t unary[][2] = {{0x0f, 0x14}, {0x4d, 0x4d}, {0x53, 0x53}, {0x5e, 0x64}, {0x67, 0x6a},
					{0x74, 0x75}, {0x7a, 0x7a}, {0x7c, 0x81}, {0x83, 0x84}, {0x87, 0x8a}, {0x94, 0x94}, {0xa0, 0xa4},
					{0xa7, 0xaa}, {0xc0, 0xc4}, {0xc7, 0xca}, {0xe0, 0xe3}, {0xec, 0xef}, {0xf8, 0xff}};
				const bool one = std::any_of(std::begin(unary), std::end(unary), [op](const uint8_t(&r)[2]) { return op >= r[0] && op <= r[1]; });
				Op(one ? 1 : 2, 1);
			}
			else
				m_ok = false; // relaxed SIMD
		}

		static void PutSleb(std::vector<uint8_t>& out, int32_t v)
		{
			for (;;)
			{
				const uint8_t b = v & 0x7f;
				v >>= 7;
				if ((v == 0 && !(b & 0x40)) || (v == -1 && (b & 0x40)))
				{
					out.push_back(b);
					return;
				}
				out.push_back(b | 0x80);
			}
		}

		void Apply(std::vector<uint8_t>& body, std::vector<std::pair<uint32_t, uint8_t>>& hints)
		{
			std::sort(m_edits.begin(), m_edits.end(), [](const Edit& a, const Edit& b) { return a.at < b.at; });
			std::vector<uint8_t> out;
			out.reserve(body.size() + m_edits.size() * 4);
			size_t from = 0;
			auto hint = hints.begin(); // in the order of the code
			auto copy_to = [&](size_t to) {
				for (; hint != hints.end() && hint->first < to; ++hint)
					hint->first = static_cast<uint32_t>(out.size() + (hint->first - from));
				out.insert(out.end(), body.begin() + from, body.begin() + to);
				from = to;
			};
			for (const Edit& e : m_edits)
			{
				copy_to(e.at);
				from += e.removed;
				if (e.kind == Edit::Offset)
				{
					out.push_back(0);
					continue;
				}
				if (e.kind == Edit::Add)
					out.push_back(0x41); // i32.const
				PutSleb(out, static_cast<int32_t>(e.value));
				if (e.kind == Edit::Add)
					out.push_back(0x6a); // i32.add
			}
			copy_to(body.size());
			body = std::move(out);
		}

		const std::vector<Arity>& m_types;
		const std::vector<uint32_t>& m_funcs;
		const uint8_t* m_p = nullptr;
		size_t m_size = 0, m_at = 0;
		bool m_ok = true;
		std::vector<Operand> m_stack;
		std::vector<Frame> m_frames;
		std::vector<Edit> m_edits;
	};
} // namespace WasmJit
