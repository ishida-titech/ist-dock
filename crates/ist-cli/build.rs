//! ビルド時に git のコミットハッシュ（＋作業ツリーの dirty 状態）を取得し、
//! `IST_GIT_HASH` 環境変数としてバイナリに埋め込む。バージョン更新は頻繁でないため、
//! 同一バージョン表記でもこの git 情報で「どのソースからビルドしたか」を保証する。
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    // 短縮コミットハッシュ。git 情報が無い（tarball 等）場合は "unknown"。
    let hash = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    // 追跡ファイルに未コミットの変更があれば dirty（untracked は無視）。
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let git_desc = if hash == "unknown" {
        hash
    } else if dirty {
        format!("{hash}-dirty")
    } else {
        hash
    };
    println!("cargo:rustc-env=IST_GIT_HASH={git_desc}");

    // 再ビルド条件。HEAD / index だけを見ていると、**作業ツリーを編集しても build.rs が
    // 再実行されず dirty 判定が更新されない**（キャッシュされた IST_GIT_HASH がそのまま
    // 埋め込まれ、変更済みのソースからビルドしたバイナリが clean を名乗る）。
    // ベンチマークの provenance 記録を汚すため、**追跡ファイル全部**を監視対象にする。
    if let Some(gitdir) = git(&["rev-parse", "--git-dir"]) {
        // commit/amend/checkout（ファイル内容が変わらない場合も含む）を捕まえる。
        println!("cargo:rerun-if-changed={gitdir}/HEAD");
        println!("cargo:rerun-if-changed={gitdir}/index");
    }
    // 追跡ファイルの編集（= dirty 化）を捕まえる。`git ls-files` は **CWD 配下のファイルを
    // CWD 相対で**返し、build.rs の CWD はクレートのディレクトリなので、素で呼ぶと
    // そのクレートの数ファイルしか拾えない（しかもパスがずれる）。`--full-name :/` で
    // リポジトリ全体をリポジトリ相対パスで列挙し、トップレベルを足して絶対パスにする。
    if let (Some(top), Some(files)) = (
        git(&["rev-parse", "--show-toplevel"]),
        git(&["ls-files", "--full-name", ":/"]),
    ) {
        for f in files.lines().filter(|l| !l.is_empty()) {
            println!("cargo:rerun-if-changed={top}/{f}");
        }
    }
}
