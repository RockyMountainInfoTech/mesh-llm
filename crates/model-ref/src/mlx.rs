use std::collections::BTreeMap;
use std::path::Path;

use super::format_model_ref;

pub fn mlx_weight_basename(file: &str) -> &str {
    Path::new(file)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(file)
}

pub fn is_split_mlx_first_shard_basename(basename: &str) -> bool {
    let Some(rest) = basename.strip_prefix("model-") else {
        return false;
    };
    let Some(rest) = rest.strip_suffix(".safetensors") else {
        return false;
    };
    let Some((left, right)) = rest.split_once("-of-") else {
        return false;
    };
    left == "00001" && right.len() == 5 && right.bytes().all(|byte| byte.is_ascii_digit())
}

pub fn is_mlx_primary_weight_file(file: &str) -> bool {
    let basename = mlx_weight_basename(file);
    basename.eq_ignore_ascii_case("model.safetensors")
        || is_split_mlx_first_shard_basename(basename)
}

pub fn mlx_folder_selector(file: &str) -> Option<&str> {
    Path::new(file)
        .parent()
        .and_then(Path::to_str)
        .filter(|folder| !folder.is_empty() && *folder != ".")
}

pub fn mlx_path_parent_prefix(file: &str) -> String {
    mlx_folder_selector(file)
        .map(|folder| format!("{folder}/"))
        .unwrap_or_default()
}

pub fn mlx_matches_folder_selector(file: &str, selector: &str) -> bool {
    mlx_folder_selector(file) == Some(selector)
}

pub fn format_mlx_display_ref(repo: &str, revision: Option<&str>, file: &str) -> String {
    match mlx_folder_selector(file) {
        Some(folder) => format_model_ref(repo, revision, Some(folder)),
        None => match revision {
            Some(revision) => format!("{repo}@{revision}"),
            None => repo.to_string(),
        },
    }
}

fn mlx_pack_key(file: &str) -> Option<String> {
    mlx_folder_selector(file).map(str::to_string)
}

pub fn collect_mlx_pack_primaries(siblings: &[String]) -> Vec<String> {
    let mut primaries: BTreeMap<Option<String>, String> = BTreeMap::new();
    for sibling in siblings {
        if !is_mlx_primary_weight_file(sibling) {
            continue;
        }
        let folder = mlx_pack_key(sibling);
        primaries.entry(folder).or_insert_with(|| sibling.clone());
    }
    primaries.into_values().collect()
}

pub fn mlx_pack_count(siblings: &[String]) -> usize {
    collect_mlx_pack_primaries(siblings).len()
}

pub fn expand_split_mlx_first_shard_paths(
    primary_file: &str,
    _repo: &str,
    _revision: &str,
) -> Vec<String> {
    let basename = mlx_weight_basename(primary_file);
    let Some(rest) = basename.strip_prefix("model-00001-of-") else {
        return Vec::new();
    };
    let Some(total_str) = rest.strip_suffix(".safetensors") else {
        return Vec::new();
    };
    if total_str.len() != 5 || !total_str.bytes().all(|byte| byte.is_ascii_digit()) {
        return Vec::new();
    }
    let Ok(count): Result<u32, _> = total_str.parse() else {
        return Vec::new();
    };
    let prefix = mlx_path_parent_prefix(primary_file);
    (1..=count)
        .map(|index| format!("{prefix}model-{index:05}-of-{total_str}.safetensors"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_nested_mlx_primaries() {
        assert!(is_mlx_primary_weight_file(
            "4-bit/model-00001-of-00003.safetensors"
        ));
        assert!(!is_mlx_primary_weight_file("4-bit/config.json"));
    }

    #[test]
    fn collects_distinct_folder_packs() {
        let siblings = vec![
            "2-bit/model-00001-of-00003.safetensors".to_string(),
            "4-bit/model-00001-of-00003.safetensors".to_string(),
            "8-bit/model-00001-of-00003.safetensors".to_string(),
            "README.md".to_string(),
        ];
        let primaries = collect_mlx_pack_primaries(&siblings);
        assert_eq!(primaries.len(), 3);
        assert_eq!(primaries[0], "2-bit/model-00001-of-00003.safetensors");
        assert_eq!(primaries[1], "4-bit/model-00001-of-00003.safetensors");
        assert_eq!(primaries[2], "8-bit/model-00001-of-00003.safetensors");
    }

    #[test]
    fn formats_folder_display_refs() {
        assert_eq!(
            format_mlx_display_ref(
                "orcarouter/pack",
                None,
                "4-bit/model-00001-of-00003.safetensors"
            ),
            "orcarouter/pack:4-bit"
        );
        assert_eq!(
            format_mlx_display_ref("org/repo", Some("main"), "model.safetensors"),
            "org/repo@main"
        );
    }

    #[test]
    fn expands_nested_shard_sets() {
        let shards = expand_split_mlx_first_shard_paths(
            "4-bit/model-00001-of-00003.safetensors",
            "org/repo",
            "main",
        );
        assert_eq!(
            shards,
            vec![
                "4-bit/model-00001-of-00003.safetensors",
                "4-bit/model-00002-of-00003.safetensors",
                "4-bit/model-00003-of-00003.safetensors",
            ]
        );
    }
}
