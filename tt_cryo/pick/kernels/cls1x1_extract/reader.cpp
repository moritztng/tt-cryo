// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Row-multicast weight + bias reader for fused Topaz 1x1 classifier + col-0 DRAM extract.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = b_args.next_compile_time_args_offset();
    constexpr uint32_t Kt = get_compile_time_arg_val(base + 0);

    constexpr uint32_t cb_w = 1;
    constexpr uint32_t cb_b = 2;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t B_BYTES = 4096;

    const uint32_t is_sender   = get_arg_val<uint32_t>(0);
    const uint32_t mcast_start = get_arg_val<uint32_t>(1);
    const uint32_t mcast_end   = get_arg_val<uint32_t>(2);
    const uint32_t num_dests   = get_arg_val<uint32_t>(3);
    const uint32_t sender_xy   = get_arg_val<uint32_t>(4);

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t sem_ready_addr = get_semaphore(0);
    const uint32_t sem_valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

    cb_reserve_back(cb_w, Kt);
    cb_reserve_back(cb_b, 1);
    const uint32_t w_ptr = get_write_ptr(cb_w);
    const uint32_t b_ptr = get_write_ptr(cb_b);

    if (is_sender) {
        const auto s_w = TensorAccessor(w_args, w_addr, TILE_BYTES);
        for (uint32_t k = 0; k < Kt; ++k) {
            noc_async_read_page(k, s_w, w_ptr + k * TILE_BYTES);
        }
        const auto s_b = TensorAccessor(b_args, b_addr, B_BYTES);
        noc_async_read_page(0, s_b, b_ptr);
        noc_async_read_barrier();
        if (num_dests > 0) {
            noc_semaphore_wait(sem_ready, num_dests);
            noc_semaphore_set(sem_ready, 0);
            const uint32_t sx = mcast_start >> 16, sy = mcast_start & 0xFFFFu;
            const uint32_t ex = mcast_end >> 16,   ey = mcast_end & 0xFFFFu;
            const uint64_t w_mcast = get_noc_multicast_addr(sx, sy, ex, ey, w_ptr);
            const uint64_t b_mcast = get_noc_multicast_addr(sx, sy, ex, ey, b_ptr);
            noc_async_write_multicast(w_ptr, w_mcast, Kt * TILE_BYTES, num_dests);
            noc_async_write_multicast(b_ptr, b_mcast, B_BYTES, num_dests);
            noc_semaphore_set(sem_valid, 1);
            const uint64_t sem_mcast = get_noc_multicast_addr(sx, sy, ex, ey, sem_valid_addr);
            noc_semaphore_set_multicast(sem_valid_addr, sem_mcast, num_dests);
            noc_async_write_barrier();
            noc_semaphore_set(sem_valid, 0);
        }
    } else {
        noc_semaphore_set(sem_valid, 0);
        const uint64_t s_noc = get_noc_addr(sender_xy >> 16, sender_xy & 0xFFFFu, sem_ready_addr);
        noc_semaphore_inc(s_noc, 1);
        noc_semaphore_wait(sem_valid, 1);
        noc_semaphore_set(sem_valid, 0);
    }

    cb_push_back(cb_w, Kt);
    cb_push_back(cb_b, 1);
}
