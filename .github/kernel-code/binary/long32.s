// Longer than any stand-in, for 32 lanes: a loop with a fixed count, high registers, workgroup
// memory below its size, a matrix product, an exchange between the two halves of a wave and a
// pair of vector instructions issued together. No buffer is touched.
	s_movk_i32 s16, 0
	v_mov_b32_e32 v200, 0
	v_mov_b32_e32 v201, 0
	v_mov_b32_e32 v202, 0
	v_mov_b32_e32 v203, 0
	v_mov_b32_e32 v204, 0
	v_mov_b32_e32 v205, 0
	v_mov_b32_e32 v206, 0
	v_mov_b32_e32 v207, 0
	v_mov_b32_e32 v210, 0x7c
.Lloop:
	.rept 1200
	v_permlanex16_b32 v239, v200, s16, s16
	v_dual_mul_f32 v220, v200, v201 :: v_dual_mul_f32 v223, v202, v203
	v_xor_b32_e32 v221, 0x4d4f4532, v220
	.endr
	v_wmma_f32_16x16x16_f16 v[224:231], v[200:207], v[200:207], v[212:219]
	ds_store_b32 v210, v239
	ds_load_b32 v222, v210
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_addk_i32 s16, 1
	s_cmp_lt_i32 s16, 3
	s_cbranch_scc1 .Lloop
	s_endpgm
