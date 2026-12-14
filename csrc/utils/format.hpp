// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// std::format needs libstdc++ >= 13; toolchains without it (e.g. DTK on Ubuntu 22.04) fall back to the fmt copy shipped with torch.
#if __has_include(<format>) && (!defined(__GLIBCXX__) || _GLIBCXX_RELEASE >= 13)
#include <format>
namespace deepinfer::fmt_impl {
using std::format;
using std::format_string;
} // namespace deepinfer::fmt_impl
#else
#ifndef FMT_HEADER_ONLY
#define FMT_HEADER_ONLY
#endif
#include <fmt/format.h>
namespace deepinfer::fmt_impl {
using fmt::format;
using fmt::format_string;
} // namespace deepinfer::fmt_impl
#endif
