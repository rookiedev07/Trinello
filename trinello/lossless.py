from dataclasses import dataclass
import heapq
import math
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


@dataclass
class CanonicalHuffmanTable:
    code_bits: list[int]
    code_lens: list[int]
    max_len: int
    lut_sym: torch.Tensor
    lut_len: torch.Tensor
    shannon_entropy: float
    avg_code_len: float


def _limit_code_lengths(counts: list[int], max_bits: int) -> list[int]:
    tot = sum(counts)
    nz = [(counts[s], s) for s in range(256) if counts[s] > 0]
    nz.sort(reverse=True)
    lens = [0] * 256
    for _, s in nz:
        lens[s] = min(max_bits, max(1, int(math.ceil(-math.log2(max(counts[s] / tot, 1e-12))))))
    kraft_cap = 1 << max_bits
    while sum((1 << (max_bits - lens[s])) for _, s in nz) > kraft_cap:
        for _, s in reversed(nz):
            if lens[s] < max_bits:
                lens[s] += 1
                if sum((1 << (max_bits - lens[x])) for _, x in nz) <= kraft_cap:
                    break
    while sum((1 << (max_bits - lens[s])) for _, s in nz) < kraft_cap:
        changed = False
        for _, s in nz:
            if lens[s] > 1:
                delta = 1 << (max_bits - lens[s])
                if sum((1 << (max_bits - lens[x])) for _, x in nz) + delta <= kraft_cap:
                    lens[s] -= 1
                    changed = True
                    break
        if not changed:
            break
    return lens


def build_canonical_huffman(symbols_u8: torch.Tensor, max_lut_bits: int = 12) -> CanonicalHuffmanTable:
    flat = symbols_u8.detach().to(torch.uint8).cpu().reshape(-1)
    total = int(flat.numel())
    counts = torch.bincount(flat.to(torch.int64), minlength=256).tolist()
    ent = 0.0
    nz = []
    for sym, c in enumerate(counts):
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
            nz.append((c, sym))

    code_lens = [0] * 256
    if len(nz) == 1:
        code_lens[nz[0][1]] = 1
    else:
        heap = [(c, idx, [sym]) for idx, (c, sym) in enumerate(nz)]
        heapq.heapify(heap)
        nxt_id = len(nz)
        while len(heap) > 1:
            c1, _, s1 = heapq.heappop(heap)
            c2, _, s2 = heapq.heappop(heap)
            for s in s1:
                code_lens[s] += 1
            for s in s2:
                code_lens[s] += 1
            heapq.heappush(heap, (c1 + c2, nxt_id, s1 + s2))
            nxt_id += 1

    max_len = max(code_lens)
    if max_len > max_lut_bits:
        code_lens = _limit_code_lengths(counts, max_lut_bits)
        max_len = max(code_lens)

    syms_by_len = sorted([s for s in range(256) if code_lens[s] > 0], key=lambda s: (code_lens[s], s))
    code_bits = [0] * 256
    code = 0
    prev_len = 0
    for s in syms_by_len:
        ln = code_lens[s]
        code <<= (ln - prev_len)
        code_bits[s] = code
        code += 1
        prev_len = ln

    lut_size = 1 << max_len
    lut_sym = torch.zeros(lut_size, dtype=torch.uint8)
    lut_len = torch.zeros(lut_size, dtype=torch.uint8)
    for s in syms_by_len:
        ln = code_lens[s]
        shift = max_len - ln
        base = code_bits[s] << shift
        span = 1 << shift
        lut_sym[base : base + span] = s
        lut_len[base : base + span] = ln

    avg_len = sum(counts[s] * code_lens[s] for s in range(256)) / max(1, total)
    return CanonicalHuffmanTable(
        code_bits=code_bits,
        code_lens=code_lens,
        max_len=max_len,
        lut_sym=lut_sym,
        lut_len=lut_len,
        shannon_entropy=ent,
        avg_code_len=avg_len,
    )


def _pack_tile_huffman_u32(sym_tiles: torch.Tensor, table: CanonicalHuffmanTable):
    n_tiles, _ = sym_tiles.shape
    cb = table.code_bits
    cl = table.code_lens
    arr = sym_tiles.to(torch.uint8).cpu().tolist()
    byte_chunks = bytearray()
    tile_bit_offsets = [0] * (n_tiles + 1)
    bit_pos = 0
    for ti in range(n_tiles):
        tile_bit_offsets[ti] = bit_pos
        buf = 0
        nbits = 0
        for s in arr[ti]:
            buf = (buf << cl[s]) | cb[s]
            nbits += cl[s]
            bit_pos += cl[s]
            while nbits >= 8:
                nbits -= 8
                byte_chunks.append((buf >> nbits) & 0xFF)
                buf &= (1 << nbits) - 1
        if nbits > 0:
            byte_chunks.append((buf << (8 - nbits)) & 0xFF)
            bit_pos += (8 - nbits)
    tile_bit_offsets[n_tiles] = bit_pos
    while len(byte_chunks) % 4 != 0:
        byte_chunks.append(0)
    byte_chunks.extend(b"\x00\x00\x00\x00\x00\x00\x00\x00")
    words = []
    for i in range(0, len(byte_chunks), 4):
        words.append(
            (byte_chunks[i] << 24)
            | (byte_chunks[i + 1] << 16)
            | (byte_chunks[i + 2] << 8)
            | byte_chunks[i + 3]
        )
    return (
        torch.tensor(words, dtype=torch.int64).to(torch.uint32),
        torch.tensor(tile_bit_offsets, dtype=torch.int32),
    )


if HAS_TRITON:
    @triton.jit
    def _trinello_unpack_bf16_u32_kernel(
        bs_u32_ptr, offs_ptr, lut_packed_ptr, sm_ptr, out_u16_ptr,
        n_tiles,
        TILE_N: tl.constexpr,
        MAX_LEN: tl.constexpr,
        BLOCK_TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tids = pid * BLOCK_TILES + tl.arange(0, BLOCK_TILES)
        tmask = tids < n_tiles
        bpos = tl.load(offs_ptr + tids, mask=tmask, other=0).to(tl.uint32)
        mask_lut = (1 << MAX_LEN) - 1
        out_base = tids * TILE_N

        w_idx = bpos >> 5
        w_cur = tl.load(bs_u32_ptr + w_idx, mask=tmask, other=0).to(tl.uint32)
        w_nxt = tl.load(bs_u32_ptr + w_idx + 1, mask=tmask, other=0).to(tl.uint32)
        bit_in_w = bpos & 31

        for j in range(TILE_N):
            sh_r = 32 - bit_in_w
            hi = w_cur << bit_in_w
            lo = tl.where(bit_in_w > 0, w_nxt >> sh_r, 0)
            window = hi | lo
            idx = ((window >> (32 - MAX_LEN)) & mask_lut).to(tl.int32)
            packed = tl.load(lut_packed_ptr + idx, mask=tmask, other=0).to(tl.uint32)
            exp8 = (packed & 0xFF).to(tl.uint16)
            ln = (packed >> 8).to(tl.uint32)

            bit_in_w = bit_in_w + ln
            advance = bit_in_w >= 32
            w_idx = tl.where(advance, w_idx + 1, w_idx)
            w_cur = tl.where(advance, w_nxt, w_cur)
            w_nxt_new = tl.load(bs_u32_ptr + w_idx + 1, mask=tmask & advance, other=0).to(tl.uint32)
            w_nxt = tl.where(advance, w_nxt_new, w_nxt)
            bit_in_w = tl.where(advance, bit_in_w - 32, bit_in_w)

            sm8 = tl.load(sm_ptr + out_base + j, mask=tmask, other=0).to(tl.uint16)
            u16 = ((sm8 & 0x80) << 8) | (exp8 << 7) | (sm8 & 0x7F)
            tl.store(out_u16_ptr + out_base + j, u16, mask=tmask)


@dataclass
class CompressedBF16Tensor:
    shape: tuple[int, ...]
    numel: int
    tile_n: int
    bitstream_u32: torch.Tensor
    tile_bit_offsets: torch.Tensor
    sign_mant_u8: torch.Tensor
    lut_packed_u16: torch.Tensor
    max_len: int
    shannon_entropy: float
    avg_code_len: float

    def to(self, device):
        return CompressedBF16Tensor(
            shape=self.shape,
            numel=self.numel,
            tile_n=self.tile_n,
            bitstream_u32=self.bitstream_u32.to(device),
            tile_bit_offsets=self.tile_bit_offsets.to(device),
            sign_mant_u8=self.sign_mant_u8.to(device),
            lut_packed_u16=self.lut_packed_u16.to(device),
            max_len=self.max_len,
            shannon_entropy=self.shannon_entropy,
            avg_code_len=self.avg_code_len,
        )

    def raw_bytes(self) -> int:
        return self.numel * 2

    def compressed_bytes(self) -> int:
        return int(
            self.bitstream_u32.numel() * 4
            + self.sign_mant_u8.numel()
            + self.tile_bit_offsets.numel() * 4
            + self.lut_packed_u16.numel() * 2
        )

    def bits_per_param(self) -> float:
        return (self.compressed_bytes() * 8.0) / max(1, self.numel)

    def compression_ratio(self) -> float:
        return self.raw_bytes() / max(1, self.compressed_bytes())

    def savings_pct(self) -> float:
        return 100.0 * (1.0 - self.compressed_bytes() / max(1, self.raw_bytes()))


def _split_bf16(w: torch.Tensor):
    u16 = w.detach().to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    exp8 = ((u16 >> 7) & 0xFF).to(torch.uint8)
    sign_mant = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).to(torch.uint8)
    return exp8, sign_mant


def _join_bf16(exp8: torch.Tensor, sign_mant: torch.Tensor) -> torch.Tensor:
    e = exp8.to(torch.int32)
    sm = sign_mant.to(torch.int32)
    u16 = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)
    return u16.to(torch.uint16).view(torch.bfloat16)


def compress_bf16_lossless(w: torch.Tensor, tile_n: int = 64, max_lut_bits: int = 12) -> CompressedBF16Tensor:
    orig_shape = tuple(w.shape)
    flat = w.detach().to(torch.bfloat16).contiguous().reshape(-1)
    numel = int(flat.numel())
    pad = (tile_n - (numel % tile_n)) % tile_n
    flat_pad = torch.cat([flat, torch.zeros(pad, dtype=torch.bfloat16, device=flat.device)]) if pad > 0 else flat
    n_tiles = flat_pad.numel() // tile_n
    exp8, sign_mant = _split_bf16(flat_pad)
    exp_tiles = exp8.view(n_tiles, tile_n).cpu()
    tbl = build_canonical_huffman(exp_tiles, max_lut_bits=max_lut_bits)
    bs_u32, tile_offs = _pack_tile_huffman_u32(exp_tiles, tbl)
    lut_packed = (tbl.lut_sym.to(torch.int32) | (tbl.lut_len.to(torch.int32) << 8)).to(torch.uint16)
    return CompressedBF16Tensor(
        shape=orig_shape,
        numel=numel,
        tile_n=tile_n,
        bitstream_u32=bs_u32,
        tile_bit_offsets=tile_offs,
        sign_mant_u8=sign_mant.cpu(),
        lut_packed_u16=lut_packed,
        max_len=tbl.max_len,
        shannon_entropy=tbl.shannon_entropy,
        avg_code_len=tbl.avg_code_len,
    )


def decompress_bf16_lossless(comp: CompressedBF16Tensor, use_triton: bool = True) -> torch.Tensor:
    n_tiles = comp.sign_mant_u8.numel() // comp.tile_n
    if use_triton and HAS_TRITON and comp.bitstream_u32.is_cuda:
        out_u16 = torch.empty(n_tiles * comp.tile_n, dtype=torch.uint16, device=comp.bitstream_u32.device)
        block_tiles = 256
        grid = ((n_tiles + block_tiles - 1) // block_tiles,)
        _trinello_unpack_bf16_u32_kernel[grid](
            comp.bitstream_u32,
            comp.tile_bit_offsets,
            comp.lut_packed_u16,
            comp.sign_mant_u8,
            out_u16,
            n_tiles,
            TILE_N=comp.tile_n,
            MAX_LEN=comp.max_len,
            BLOCK_TILES=block_tiles,
            num_warps=8,
        )
        return out_u16[: comp.numel].view(torch.bfloat16).view(comp.shape)

    words = comp.bitstream_u32.to(torch.int64).cpu().tolist()
    offs = comp.tile_bit_offsets.cpu().tolist()
    lp = comp.lut_packed_u16.to(torch.int32).cpu().tolist()
    mask = (1 << comp.max_len) - 1
    out_exp = [0] * (n_tiles * comp.tile_n)
    for ti in range(n_tiles):
        bpos = offs[ti]
        w_idx = bpos >> 5
        bit_in_w = bpos & 31
        w_cur = words[w_idx] & 0xFFFFFFFF
        w_nxt = words[w_idx + 1] & 0xFFFFFFFF
        base = ti * comp.tile_n
        for j in range(comp.tile_n):
            hi = (w_cur << bit_in_w) & 0xFFFFFFFF
            lo = (w_nxt >> (32 - bit_in_w)) if bit_in_w > 0 else 0
            window = hi | lo
            idx = (window >> (32 - comp.max_len)) & mask
            p = lp[idx]
            out_exp[base + j] = p & 0xFF
            bit_in_w += p >> 8
            if bit_in_w >= 32:
                bit_in_w -= 32
                w_idx += 1
                w_cur = w_nxt
                w_nxt = words[w_idx + 1] & 0xFFFFFFFF
    exp8 = torch.tensor(out_exp, dtype=torch.uint8)
    rec = _join_bf16(exp8, comp.sign_mant_u8.cpu())[: comp.numel].view(comp.shape)
    return rec.to(comp.bitstream_u32.device)
