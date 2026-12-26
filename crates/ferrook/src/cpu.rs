// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Whether the CPU has the instructions that the engine was built for.
//!
//! A build for newer x86-64 CPUs uses their instructions everywhere. On an
//! older CPU it would end at the first of them, with "illegal instruction" at
//! best, and a GUI would only show that the engine is gone. So the program asks
//! the CPU before anything else, and says which download to take instead.
//! (That reaches CPUs with AVX, so those since 2011. On others a build for AVX2
//! still ends without a word, as the start of the program, before `main`, uses
//! AVX already.)

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

/// What an x86-64 CPU says of itself: the words of CPUID that name its
/// instructions, and which registers the operating system keeps for each
/// program (XCR0), as without that AVX is of no use (Intel's Software
/// Developer's Manual, volume 2, "CPUID", and volume 1, chapter 14).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Cpu {
    /// Leaf 1, ECX.
    basic: u32,
    /// Leaf 7, EBX.
    further: u32,
    /// Leaf 0x8000_0001, ECX.
    extended: u32,
    /// XCR0's low half; 0 where the system does not tell.
    kept: u32,
}

#[cfg(target_arch = "x86_64")]
impl Cpu {
    /// The CPU that this program runs on.
    #[allow(unsafe_code)]
    fn here() -> Cpu {
        let basic = __cpuid(1).ecx;
        let further = if __cpuid(0).eax >= 7 {
            __cpuid_count(7, 0).ebx
        } else {
            0
        };
        let extended = if __cpuid(0x8000_0000).eax > 0x8000_0000 {
            __cpuid(0x8000_0001).ecx
        } else {
            0
        };
        let kept = if basic & (1 << 27) == 0 {
            0
        } else {
            // SAFETY: XGETBV is there where the system has turned it on, which
            // is what bit 27 (OSXSAVE) says.
            unsafe { _xgetbv(0) as u32 }
        };
        Cpu {
            basic,
            further,
            extended,
            kept,
        }
    }

    /// Whether it has all of the third level of x86-64 but BMI2: AVX, AVX2,
    /// F16C, FMA, MOVBE, BMI1 and LZCNT.
    fn has_avx2(self) -> bool {
        let basic = 1 << 12 | 1 << 22 | 1 << 28 | 1 << 29;
        let further = 1 << 3 | 1 << 5;
        self.basic & basic == basic
            && self.further & further == further
            && self.extended & (1 << 5) != 0
            && self.kept & 0b110 == 0b110
    }

    fn has_bmi2(self) -> bool {
        self.further & (1 << 8) != 0
    }

    /// Whether it has the fourth level's AVX-512: F, DQ, CD, BW and VL.
    fn has_avx512(self) -> bool {
        let further = 1 << 16 | 1 << 17 | 1 << 28 | 1 << 30 | 1 << 31;
        self.further & further == further && self.kept & 0b1110_0110 == 0b1110_0110
    }

    /// Whether it has what the second level adds to the first and a compiler
    /// uses: SSE3, SSSE3, SSE4.1, SSE4.2 and POPCNT.
    fn has_sse42(self) -> bool {
        let basic = 1 | 1 << 9 | 1 << 19 | 1 << 20 | 1 << 23;
        self.basic & basic == basic
    }

    /// The message for a user whose CPU lacks what this build needs.
    fn complaint(self) -> Option<&'static str> {
        if cfg!(target_feature = "avx512bw") && !self.has_avx512() {
            Some(
                "info string This engine was built for CPUs with AVX-512, which this one lacks. \
                 Take the download whose name ends in bmi2, avx2 or v2 instead.\n",
            )
        } else if cfg!(target_feature = "avx2") && !self.has_avx2() {
            Some(
                "info string This engine was built for CPUs with AVX2, which this one lacks. \
                 Take the download whose name ends in v2 instead.\n",
            )
        } else if cfg!(target_feature = "bmi2") && !self.has_bmi2() {
            Some(
                "info string This engine was built for CPUs with BMI2, which this one lacks. \
                 Take the download whose name ends in avx2 instead.\n",
            )
        } else if cfg!(target_feature = "sse4.2") && !self.has_sse42() {
            Some(
                "info string This engine was built for CPUs with SSE4.2 and POPCNT, which this \
                 one lacks. \"cargo install ferrook\" builds one for it.\n",
            )
        } else {
            None
        }
    }
}

/// What to tell a user whose CPU lacks instructions that the engine was built
/// for; none if it has them. The text is ready to print, as formatting one
/// might need the very instructions.
pub fn complaint() -> Option<&'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        Cpu::here().complaint()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_cpu_can_run_these_tests() {
        assert_eq!(complaint(), None);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_registers_agree_with_the_standard_library() {
        // The library says yes without asking for what the build has anyway.
        let cpu = Cpu::here();
        assert_eq!(
            cpu.has_sse42(),
            std::arch::is_x86_feature_detected!("ssse3")
                && std::arch::is_x86_feature_detected!("sse4.2")
                && std::arch::is_x86_feature_detected!("popcnt")
        );
        assert_eq!(
            cpu.has_avx2(),
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("movbe")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("lzcnt")
        );
        assert_eq!(cpu.has_bmi2(), std::arch::is_x86_feature_detected!("bmi2"));
        assert_eq!(
            cpu.has_avx512(),
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512cd")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn an_old_cpu_is_told_what_to_take() {
        let none = Cpu {
            basic: 0,
            further: 0,
            extended: 0,
            kept: 0,
        };
        let said = none.complaint();
        if cfg!(target_feature = "avx512bw") {
            assert!(said.is_some_and(|text| text.contains("AVX-512")));
        } else if cfg!(target_feature = "avx2") {
            assert!(said.is_some_and(|text| text.contains("AVX2")));
        } else if cfg!(target_feature = "bmi2") {
            assert!(said.is_some_and(|text| text.contains("BMI2")));
        } else if cfg!(target_feature = "sse4.2") {
            assert!(said.is_some_and(|text| text.contains("SSE4.2")));
        } else {
            assert_eq!(said, None);
        }
        // A CPU that has the instructions, but a system that does not keep the
        // registers they need.
        let kept = Cpu {
            kept: 0,
            ..Cpu::here()
        };
        assert!(!kept.has_avx2() && !kept.has_avx512());
    }
}
