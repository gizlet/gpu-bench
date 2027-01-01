//! What a driver says that it offers beyond the commands of its version:
//! extensions, optional features, formats and limits. Two lists show what one
//! driver has and the other lacks.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What can be done with a format: the letter that stands for it in a result, and its names.
pub const USES: [(char, &str, &str); 13] = [
    ('s', "采样", "sampled"),
    ('l', "线性过滤", "filtered"),
    ('i', "图像读写", "image"),
    ('a', "图像原子操作", "image atomics"),
    ('c', "渲染", "color"),
    ('b', "混合", "blended"),
    ('d', "深度模板", "depth or stencil"),
    ('m', "多重采样", "4 samples"),
    ('r', "blit 来源", "blit source"),
    ('w', "blit 目标", "blit target"),
    ('t', "纹素缓冲", "texel buffer"),
    ('u', "可写纹素缓冲", "storage texel buffer"),
    ('v', "顶点", "vertex"),
];

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriverFeatures {
    /// Extensions of OpenGL ES and EGL, or of Vulkan's instance and device.
    pub extensions: Vec<String>,
    /// The optional features of Vulkan 1.0 that are there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub optional: Vec<String>,
    /// Formats, and the letters of `USES` for what can be done with each.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub formats: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub limits: BTreeMap<String, i64>,
}

/// What one driver has and the other lacks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Beyond {
    pub optional: Vec<String>,
    pub extensions: Vec<String>,
    /// Formats with the letters of the uses that only this side has.
    pub formats: Vec<(String, String)>,
    /// Limits that go further: the name, the value here, and the one of the other side.
    pub limits: Vec<(String, i64, i64)>,
}

/// A line of a list of differences: a heading, or a name with a note.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub heading: bool,
    pub text: String,
    pub note: String,
}

impl Beyond {
    pub fn lines(&self, zh: bool) -> Vec<Line> {
        let mut out = Vec::new();
        let mut part = |title: (&str, &str), entries: Vec<(String, String)>| {
            if entries.is_empty() {
                return;
            }
            let title = if zh { title.0 } else { title.1 };
            out.push(Line { heading: true, text: format!("{title} {}", entries.len()), note: String::new() });
            out.extend(entries.into_iter().map(|(text, note)| Line { heading: false, text, note }));
        };
        let plain = |names: &[String]| names.iter().map(|n| (n.clone(), String::new())).collect();
        part(("可选功能", "Optional features"), plain(&self.optional));
        part(("扩展", "Extensions"), plain(&self.extensions));
        let formats = self.formats.iter().map(|(name, uses)| (name.clone(), use_names(uses, zh))).collect();
        part(("格式", "Formats"), formats);
        let limits = self.limits.iter().map(|(name, here, there)| (name.clone(), format!("{here} ({there})")));
        part(("更宽的上限", "Wider limits"), limits.collect());
        out
    }

    /// The same for a terminal, each list in lines of its own.
    pub fn text(&self) -> String {
        let list = |title: &str, entries: Vec<String>| match entries.len() {
            0 => String::new(),
            n => format!("    {title} ({n}): {}\n", entries.join(", ")),
        };
        let formats = self.formats.iter().map(|(name, uses)| format!("{name} ({})", use_names(uses, false)));
        let limits = self.limits.iter().map(|(name, here, there)| format!("{name} {here} ({there})"));
        list("optional features", self.optional.clone())
            + &list("extensions", self.extensions.clone())
            + &list("formats", formats.collect())
            + &list("wider limits", limits.collect())
    }
}

/// Alignments and negative limits are better when they are small.
fn smaller_is_better(limit: &str) -> bool {
    limit.starts_with("min")
        || limit.starts_with("MIN_")
        || limit.starts_with("optimal")
        || ["bufferImageGranularity", "nonCoherentAtomSize"].contains(&limit)
}

impl DriverFeatures {
    /// How many uses all formats have together.
    pub fn format_uses(&self) -> usize {
        self.formats.values().map(|uses| uses.chars().count()).sum()
    }

    /// `143 extensions, 28 optional features, 901 uses of formats`
    pub fn summary(&self) -> String {
        let mut out = format!("{} extensions", self.extensions.len());
        if !self.optional.is_empty() {
            out += &format!(", {} optional features", self.optional.len());
        }
        if !self.formats.is_empty() {
            out += &format!(", {} uses of formats", self.format_uses());
        }
        out
    }

    pub fn beyond(&self, other: &Self) -> Beyond {
        let only = |mine: &[String], theirs: &[String]| -> Vec<String> {
            let theirs: std::collections::HashSet<&String> = theirs.iter().collect();
            mine.iter().filter(|name| !theirs.contains(name)).cloned().collect()
        };
        let uses = |(name, mine): (&String, &String)| {
            let theirs = other.formats.get(name).map_or("", String::as_str);
            let more: String = mine.chars().filter(|&c| !theirs.contains(c)).collect();
            (!more.is_empty()).then(|| (name.clone(), more))
        };
        let limit = |(name, &mine): (&String, &i64)| {
            let theirs = *other.limits.get(name)?;
            let further = if smaller_is_better(name) { mine < theirs } else { mine > theirs };
            further.then(|| (name.clone(), mine, theirs))
        };
        Beyond {
            optional: only(&self.optional, &other.optional),
            extensions: only(&self.extensions, &other.extensions),
            formats: self.formats.iter().filter_map(uses).collect(),
            limits: self.limits.iter().filter_map(limit).collect(),
        }
    }
}

/// The names of the uses behind the letters.
pub fn use_names(letters: &str, zh: bool) -> String {
    let names = USES.iter().filter(|u| letters.contains(u.0)).map(|u| if zh { u.1 } else { u.2 });
    names.collect::<Vec<_>>().join(if zh { "、" } else { ", " })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features(extensions: &[&str], formats: &[(&str, &str)], limits: &[(&str, i64)]) -> DriverFeatures {
        DriverFeatures {
            extensions: extensions.iter().map(|s| s.to_string()).collect(),
            optional: Vec::new(),
            formats: formats.iter().map(|(n, u)| (n.to_string(), u.to_string())).collect(),
            limits: limits.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
        }
    }

    #[test]
    fn what_only_one_driver_has_is_found_on_both_sides() {
        let a = features(
            &["VK_A", "VK_B"],
            &[("R8_UNORM", "slc"), ("D16_UNORM", "sd")],
            &[("maxImageDimension2D", 16384), ("minUniformBufferOffsetAlignment", 16), ("minTexelOffset", -8)],
        );
        let b = features(
            &["VK_B", "VK_C"],
            &[("R8_UNORM", "sb")],
            &[("maxImageDimension2D", 65536), ("minUniformBufferOffsetAlignment", 64), ("minTexelOffset", -32)],
        );
        let (only_a, only_b) = (a.beyond(&b), b.beyond(&a));
        assert_eq!((&only_a.extensions[..], &only_b.extensions[..]), (&["VK_A".into()][..], &["VK_C".into()][..]));
        assert_eq!(only_a.formats, [("D16_UNORM".into(), "sd".into()), ("R8_UNORM".into(), "lc".into())]);
        assert_eq!(only_b.formats, [("R8_UNORM".into(), "b".into())]);
        // A small alignment goes further, and so does an offset far below zero.
        assert_eq!(only_a.limits, [("minUniformBufferOffsetAlignment".into(), 16, 64)]);
        assert_eq!(only_b.limits, [("maxImageDimension2D".into(), 65536, 16384), ("minTexelOffset".into(), -32, -8)]);
        assert_eq!(a.beyond(&a), Beyond::default());
        let lines = only_b.lines(false);
        let heads: Vec<&str> = lines.iter().filter(|l| l.heading).map(|l| &l.text[..]).collect();
        assert_eq!(heads, ["Extensions 1", "Formats 1", "Wider limits 2"]);
        assert_eq!((&lines[3].text[..], &lines[3].note[..]), ("R8_UNORM", "blended"));
        assert!(only_b.text().contains("wider limits (2): maxImageDimension2D 65536 (16384), minTexelOffset -32 (-8)"));
        assert_eq!(a.summary(), "2 extensions, 5 uses of formats");
        assert_eq!(
            (use_names("lc", true), use_names("sb", false)),
            ("线性过滤、渲染".into(), "sampled, blended".into())
        );
    }

    #[test]
    fn each_use_has_a_letter_of_its_own() {
        let letters: std::collections::HashSet<char> = USES.iter().map(|u| u.0).collect();
        assert_eq!(letters.len(), USES.len());
    }
}
