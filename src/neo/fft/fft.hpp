// SPDX-License-Identifier: MIT

#pragma once

#include <neo/config.hpp>

#include <neo/algorithm/copy.hpp>
#include <neo/container/mdspan.hpp>
#include <neo/fft/order.hpp>

#include <neo/fft/reference/c2c_dif3_plan.hpp>
#include <neo/fft/reference/c2c_dif5_plan.hpp>
#include <neo/fft/reference/c2c_dit2_plan.hpp>
#include <neo/fft/reference/c2c_dit4_plan.hpp>
#include <neo/fft/reference/c2c_stockham_dif2_plan.hpp>
#include <neo/fft/reference/c2c_stockham_dif3_plan.hpp>
#include <neo/fft/reference/c2c_stockham_dif4_plan.hpp>
#include <neo/fft/reference/c2c_stockham_dif5_plan.hpp>
#include <neo/fft/reference/c2c_stockham_dif8_plan.hpp>
#include <neo/fft/reference/c2c_stockham_dit4_plan.hpp>

#ifdef NEO_HAS_APPLE_ACCELERATE
    #include <neo/fft/backend/vdsp.hpp>
#endif

#ifdef NEO_HAS_INTEL_IPP
    #include <neo/fft/backend/ipp.hpp>
#endif

#ifdef NEO_HAS_INTEL_MKL
    #include <neo/fft/backend/mkl.hpp>
#endif

namespace neo::fft {

#ifdef NEO_HAS_APPLE_ACCELERATE
/// \ingroup neo-fft
template<complex Complex>
using fft_plan = apple_vdsp_fft_plan<Complex>;
#elifdef NEO_HAS_INTEL_IPP
/// \ingroup neo-fft
template<complex Complex>
using fft_plan = intel_ipp_fft_plan<Complex>;
#elifdef NEO_HAS_INTEL_MKL
/// \ingroup neo-fft
template<complex Complex>
using fft_plan = intel_mkl_fft_plan<Complex>;
#else
/// \ingroup neo-fft
template<complex Complex>
using fft_plan = c2c_dit2_plan<Complex>;
#endif

/// \ingroup neo-fft
template<typename Plan, inout_vector Vec>
constexpr auto fft(Plan& plan, Vec inout) -> void
{
    plan(inout, direction::forward);
}

/// \ingroup neo-fft
template<typename Plan, in_vector InVec, out_vector OutVec>
constexpr auto fft(Plan& plan, InVec input, OutVec output) -> void
{
    if constexpr (requires { plan(input, output, direction::forward); }) {
        plan(input, output, direction::forward);
    } else {
        copy(input, output);
        fft(plan, output);
    }
}

/// \ingroup neo-fft
template<typename Plan, inout_vector Vec>
constexpr auto ifft(Plan& plan, Vec inout) -> void
{
    plan(inout, direction::backward);
}

/// \ingroup neo-fft
template<typename Plan, in_vector InVec, out_vector OutVec>
constexpr auto ifft(Plan& plan, InVec input, OutVec output) -> void
{
    if constexpr (requires { plan(input, output, direction::backward); }) {
        plan(input, output, direction::backward);
    } else {
        copy(input, output);
        ifft(plan, output);
    }
}

}  // namespace neo::fft
