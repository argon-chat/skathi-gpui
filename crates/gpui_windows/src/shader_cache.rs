//! vue-native: a file per compiled app effect, so fxc runs once per effect
//! and compiler rather than at every launch.
//!
//! Only the HLSL to DXBC step is kept. DXBC does not depend on the adapter or
//! the driver, so neither is part of the key; pipeline state objects are left
//! to the driver's own cache. The folder is the host's
//! ([`gpui::set_shader_cache_dir`]); without one nothing is read or written.
//!
//! An entry is `<key>.dxbc`, the key being SHA-256 over everything that
//! decides fxc's output (see [`EntryKey::digest`]). Its content is a
//! [`HEADER_LEN`]-byte header (magic, format version, payload length, SHA-256
//! of the payload) and then the DXBC. Anything wrong with an entry makes it a
//! miss: the shader is compiled as without a cache and the entry rewritten.
//! Nothing here fails a compile that would have succeeded without it.
//!
//! A staging file (`.<pid>-<n>.part`) whose writer died before the rename is
//! removed by a later eviction once it is a day old.

use std::{
    fs::{self, File, OpenOptions},
    io::Write as _,
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context as _, Result};
use sha2::{Digest as _, Sha256};

use crate::directx_renderer::shader_resources;

/// Part of every key and every header; bump it to drop every existing entry.
const FORMAT_VERSION: u32 = 1;
const MAGIC: [u8; 4] = *b"SKDX";
/// Magic, format version, payload length, payload SHA-256.
const HEADER_LEN: usize = 4 + 4 + 8 + 32;
/// After a write, the oldest entries go until the folder holds at most this.
const MAX_FOLDER_BYTES: u64 = 32 * 1024 * 1024;
/// What every DXBC container starts with.
const DXBC_MAGIC: &[u8] = b"DXBC";
const EXTENSION: &str = "dxbc";
const TEMPORARY_EXTENSION: &str = "part";
/// A staging file older than this is one whose writer died before the rename;
/// a live write takes milliseconds.
const STALE_TEMPORARY: Duration = Duration::from_secs(24 * 60 * 60);
/// `SK_SHADER_CACHE=0` keeps the cache off for a launch.
const SWITCH_ENV: &str = "SK_SHADER_CACHE";

static NEXT_TEMPORARY: AtomicU64 = AtomicU64::new(0);
static WRITE_FAILURE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Compiles an app effect's HLSL to DXBC, or reads the result of an earlier
/// compile of the same input. `entry` and `target` are NUL-terminated, as for
/// [`shader_resources::compile_hlsl_source`].
///
/// With `SK_DX12_TIMINGS=1`, logs one line per call: hit or miss, and the
/// compile time on a miss.
pub(crate) fn compile_hlsl(source: &str, name: &str, entry: &str, target: &str) -> Result<Vec<u8>> {
    let started = Instant::now();
    let folder = folder();
    let key = EntryKey {
        source,
        name,
        entry,
        target,
        flags: shader_resources::compile_flags(),
        // `folder` is `None` when the version is unknown.
        compiler: folder
            .as_ref()
            .and_then(|_| compiler_version())
            .unwrap_or_default(),
    };
    let (bytecode, outcome) = compile_in(
        folder.as_deref().map(|folder| (folder, &key)),
        MAX_FOLDER_BYTES,
        || fxc(&key),
    )?;
    if timings() {
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
        let entry = entry.trim_end_matches('\0');
        match outcome {
            Outcome::Hit => {
                log::info!("[DX12 shader cache] {name} {entry} hit read_ms={elapsed_ms:.3}")
            }
            Outcome::Miss => {
                log::info!("[DX12 shader cache] {name} {entry} miss compile_ms={elapsed_ms:.3}")
            }
            Outcome::Off => {
                log::info!("[DX12 shader cache] {name} {entry} off compile_ms={elapsed_ms:.3}")
            }
        }
    }
    Ok(bytecode)
}

/// Runs fxc, as without a cache.
fn fxc(key: &EntryKey) -> Result<Vec<u8>> {
    let blob = shader_resources::compile_hlsl_source(key.source, key.name, key.entry, key.target)?;
    // SAFETY: a compiler blob owns its bytecode for the duration of the borrow.
    let bytecode =
        unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()) };
    Ok(bytecode.to_vec())
}

/// The host's folder, unless `SK_SHADER_CACHE=0` or the compiler's version is
/// unknown.
fn folder() -> Option<PathBuf> {
    static SWITCHED_OFF: OnceLock<bool> = OnceLock::new();
    let off = *SWITCHED_OFF
        .get_or_init(|| std::env::var_os(SWITCH_ENV).is_some_and(|value| value == "0"));
    if off {
        return None;
    }
    let folder = gpui::shader_cache_dir()?;
    compiler_version()?;
    Some(folder)
}

fn timings() -> bool {
    static TIMINGS: OnceLock<bool> = OnceLock::new();
    *TIMINGS.get_or_init(|| std::env::var_os("SK_DX12_TIMINGS").is_some_and(|value| value == "1"))
}

/// The file version of the `d3dcompiler_47.dll` that `D3DCompile` loads, read once.
fn compiler_version() -> Option<u64> {
    static VERSION: OnceLock<Option<u64>> = OnceLock::new();
    *VERSION.get_or_init(|| {
        let version = read_compiler_version();
        if version.is_none() {
            log::warn!("The shader cache is off: d3dcompiler_47.dll's version cannot be read");
        }
        version
    })
}

fn read_compiler_version() -> Option<u64> {
    use std::ffi::c_void;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileVersionInfoSizeW, GetFileVersionInfoW, VS_FIXEDFILEINFO, VerQueryValueW,
    };

    // A bare name goes through the `LoadLibrary` search order, so this finds the
    // file `D3DCompile` will load whether or not it is loaded yet (it may be
    // delay-loaded, and a cache hit means it never is).
    let name: Vec<u16> = "d3dcompiler_47.dll".encode_utf16().chain([0]).collect();
    // SAFETY: `name` is NUL-terminated; the handle argument may be null.
    let size = unsafe { GetFileVersionInfoSizeW(name.as_ptr(), std::ptr::null_mut()) };
    if size == 0 {
        return None;
    }
    let mut data = vec![0u8; size as usize];
    // SAFETY: `data` holds the `size` bytes the call may write.
    if unsafe { GetFileVersionInfoW(name.as_ptr(), 0, size, data.as_mut_ptr().cast()) } == 0 {
        return None;
    }
    let mut info: *mut c_void = std::ptr::null_mut();
    let mut info_length = 0u32;
    let root = [u16::from(b'\\'), 0];
    // SAFETY: the query points `info` into `data`, which outlives its use below.
    let found = unsafe {
        VerQueryValueW(
            data.as_ptr().cast(),
            root.as_ptr(),
            &mut info,
            &mut info_length,
        )
    };
    if found == 0
        || info.is_null()
        || (info_length as usize) < std::mem::size_of::<VS_FIXEDFILEINFO>()
    {
        return None;
    }
    // SAFETY: checked above to be a whole VS_FIXEDFILEINFO inside `data`.
    let info = unsafe { std::ptr::read_unaligned(info.cast::<VS_FIXEDFILEINFO>()) };
    Some((u64::from(info.dwFileVersionMS) << 32) | u64::from(info.dwFileVersionLS))
}

/// What decides fxc's output.
struct EntryKey<'a> {
    source: &'a str,
    name: &'a str,
    entry: &'a str,
    target: &'a str,
    /// As passed to `D3DCompile`.
    flags: u32,
    compiler: u64,
}

impl EntryKey<'_> {
    /// SHA-256 over each part, length-prefixed, in a fixed order.
    fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        let mut part = |bytes: &[u8]| {
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        };
        part(&FORMAT_VERSION.to_le_bytes());
        part(self.source.as_bytes());
        part(self.name.as_bytes());
        part(self.entry.as_bytes());
        part(self.target.as_bytes());
        part(&self.flags.to_le_bytes());
        part(&self.compiler.to_le_bytes());
        format!("{:x}", hasher.finalize())
    }
}

/// Whether `name` is an entry's: [`EntryKey::digest`] (64 lowercase hex
/// digits) and the extension.
fn is_entry_name(name: &str) -> bool {
    name.strip_suffix(EXTENSION)
        .and_then(|rest| rest.strip_suffix('.'))
        .is_some_and(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Hit,
    Miss,
    Off,
}

fn compile_in(
    cache: Option<(&Path, &EntryKey)>,
    max_folder_bytes: u64,
    compile: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<(Vec<u8>, Outcome)> {
    let Some((folder, key)) = cache else {
        return Ok((compile()?, Outcome::Off));
    };
    let path = folder.join(format!("{}.{EXTENSION}", key.digest()));
    if let Some(bytecode) = read_entry(&path) {
        return Ok((bytecode, Outcome::Hit));
    }
    let bytecode = compile()?;
    match write_entry(folder, &path, &bytecode) {
        Ok(()) => evict(folder, max_folder_bytes),
        Err(error) => {
            if !WRITE_FAILURE_LOGGED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "Writing the shader cache in {} failed: {error:#}",
                    folder.display()
                );
            }
        }
    }
    Ok((bytecode, Outcome::Miss))
}

/// The entry's DXBC, or `None` for anything but a whole, intact entry.
fn read_entry(path: &Path) -> Option<Vec<u8>> {
    let mut content = fs::read(path).ok()?;
    let header = content.get(..HEADER_LEN)?;
    let (magic, rest) = header.split_at(4);
    let (version, rest) = rest.split_at(4);
    let (length, digest) = rest.split_at(8);
    if magic != MAGIC || u32::from_le_bytes(version.try_into().ok()?) != FORMAT_VERSION {
        return None;
    }
    let length = u64::from_le_bytes(length.try_into().ok()?);
    if length == 0 || content.len() as u64 - HEADER_LEN as u64 != length {
        return None;
    }
    if Sha256::digest(&content[HEADER_LEN..]).as_slice() != digest {
        return None;
    }
    // Intact but not bytecode: only a foreign writer gets here, and a device that
    // refused it would otherwise refuse the same entry at every launch.
    if !content[HEADER_LEN..].starts_with(DXBC_MAGIC) {
        return None;
    }
    content.drain(..HEADER_LEN);
    Some(content)
}

/// Writes the entry beside its final name and renames it into place, so a
/// reader in another window or process sees the old entry or the new one,
/// never part of one.
fn write_entry(folder: &Path, path: &Path, bytecode: &[u8]) -> Result<()> {
    fs::create_dir_all(folder).context("creating the folder")?;
    let mut temporary = Temporary::create(folder)?;
    let file = temporary.file.as_mut().context("staging file is missing")?;
    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    header.extend_from_slice(&(bytecode.len() as u64).to_le_bytes());
    header.extend_from_slice(&Sha256::digest(bytecode));
    file.write_all(&header)?;
    file.write_all(bytecode)?;
    file.flush()?;
    drop(temporary.file.take());
    fs::rename(&temporary.path, path).context("publishing the entry")?;
    temporary.published = true;
    Ok(())
}

/// A staging file, removed unless it was renamed into place.
struct Temporary {
    path: PathBuf,
    file: Option<File>,
    published: bool,
}

impl Temporary {
    fn create(folder: &Path) -> Result<Self> {
        for _ in 0..32 {
            let path = folder.join(format!(
                ".{}-{}.{TEMPORARY_EXTENSION}",
                std::process::id(),
                NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => {
                    return Ok(Self {
                        path,
                        file: Some(file),
                        published: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error).context("creating a staging file"),
            }
        }
        anyhow::bail!("no free staging file name")
    }
}

/// Whether `name` is one [`Temporary::create`] makes: `.<pid>-<n>.part`, both
/// numbers decimal.
fn is_temporary_name(name: &str) -> bool {
    let Some(stem) = name
        .strip_prefix('.')
        .and_then(|rest| rest.strip_suffix(TEMPORARY_EXTENSION))
        .and_then(|rest| rest.strip_suffix('.'))
    else {
        return false;
    };
    let decimal = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    stem.split_once('-')
        .is_some_and(|(pid, index)| decimal(pid) && decimal(index))
}

impl Drop for Temporary {
    fn drop(&mut self) {
        drop(self.file.take());
        if !self.published {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Removes the oldest entries, by modification time, until the folder's
/// entries add up to at most `max_bytes`. Evicting an entry still in use costs
/// one compile. Staging files older than [`STALE_TEMPORARY`] go too; they do
/// not count towards `max_bytes`. Only names this module makes are counted or
/// removed; nothing else in the folder is touched.
fn evict(folder: &Path, max_bytes: u64) {
    let Ok(listing) = fs::read_dir(folder) else {
        return;
    };
    let now = SystemTime::now();
    let mut entries = listing
        .filter_map(|item| {
            let item = item.ok()?;
            let name = item.file_name();
            let name = name.to_str()?;
            let temporary = is_temporary_name(name);
            if !temporary && !is_entry_name(name) {
                return None;
            }
            let path = item.path();
            let metadata = item.metadata().ok()?;
            if !metadata.is_file() {
                return None;
            }
            if temporary {
                // A modification time in the future counts as fresh.
                let stale = metadata.modified().ok().is_some_and(|modified| {
                    now.duration_since(modified)
                        .is_ok_and(|age| age >= STALE_TEMPORARY)
                });
                if stale {
                    let _ = fs::remove_file(&path);
                }
                return None;
            }
            Some((metadata.modified().ok(), metadata.len(), path))
        })
        .collect::<Vec<_>>();
    let mut total = entries.iter().map(|(_, length, _)| length).sum::<u64>();
    if total <= max_bytes {
        return;
    }
    entries.sort_by_key(|(modified, _, _)| *modified);
    for (_, length, path) in entries {
        if total <= max_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total -= length;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "gpui-shader-cache-{}-{}",
                std::process::id(),
                NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn entries(&self) -> Vec<PathBuf> {
            let mut entries = fs::read_dir(&self.0)
                .unwrap()
                .map(|item| item.unwrap().path())
                .collect::<Vec<_>>();
            entries.sort();
            entries
        }

        fn names(&self) -> Vec<String> {
            self.entries()
                .iter()
                .map(|path| path.file_name().unwrap().to_str().unwrap().to_owned())
                .collect()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A name an entry could have; `index` stands in for the digest.
    fn entry_name(index: u64) -> String {
        format!("{index:064x}.{EXTENSION}")
    }

    /// The built-in frost effect's generated HLSL, which reaches fxc the way an app's does.
    fn frost() -> String {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("effects");
        let app = gpui::AppEffects::from_dir(&dir).unwrap();
        let (_, source) = app.effects()[0].hlsl.get("HLSL").unwrap();
        source.to_owned()
    }

    fn key<'a>(source: &'a str, flags: u32) -> EntryKey<'a> {
        EntryKey {
            source,
            name: "frost.hlsl",
            entry: "effect_fragment\0",
            target: "ps_5_1\0",
            flags,
            compiler: 1,
        }
    }

    /// Compiles through the cache with the real fxc, counting its calls.
    fn compile(folder: &Folder, key: &EntryKey, calls: &Cell<u32>) -> (Vec<u8>, Outcome) {
        compile_in(Some((&folder.0, key)), MAX_FOLDER_BYTES, || {
            calls.set(calls.get() + 1);
            fxc(key)
        })
        .unwrap()
    }

    #[test]
    fn a_second_compile_takes_the_entry_without_fxc() {
        let folder = Folder::new();
        let source = frost();
        let key = key(&source, shader_resources::compile_flags());
        let calls = Cell::new(0);
        let (first, outcome) = compile(&folder, &key, &calls);
        assert_eq!((outcome, calls.get()), (Outcome::Miss, 1));
        assert_eq!(&first[..4], b"DXBC");
        let (second, outcome) = compile(&folder, &key, &calls);
        assert_eq!((outcome, calls.get()), (Outcome::Hit, 1));
        assert_eq!(first, second);
        let entries = folder.entries();
        assert_eq!(entries.len(), 1, "one entry, no staging file left");
        assert_eq!(
            entries[0].file_name().unwrap().to_str().unwrap(),
            format!("{}.dxbc", key.digest())
        );
        assert_eq!(
            fs::metadata(&entries[0]).unwrap().len(),
            (HEADER_LEN + first.len()) as u64
        );
    }

    #[test]
    fn a_truncated_or_altered_entry_compiles_again_and_is_replaced() {
        let folder = Folder::new();
        let source = frost();
        let key = key(&source, shader_resources::compile_flags());
        let calls = Cell::new(0);
        compile(&folder, &key, &calls);
        let path = folder.entries().remove(0);
        let intact = fs::read(&path).unwrap();

        let truncated = intact[..intact.len() - 1].to_vec();
        let mut altered = intact.clone();
        *altered.last_mut().unwrap() ^= 1;
        let mut other_version = intact.clone();
        other_version[4] ^= 1;
        let mut long = intact.clone();
        long.push(0);
        let header_only = intact[..HEADER_LEN].to_vec();
        for (case, damaged) in [
            ("truncated", truncated),
            ("altered", altered),
            ("format version", other_version),
            ("trailing byte", long),
            ("header only", header_only),
            ("empty", Vec::new()),
        ] {
            fs::write(&path, damaged).unwrap();
            let before = calls.get();
            let (again, outcome) = compile(&folder, &key, &calls);
            assert_eq!(
                (outcome, calls.get()),
                (Outcome::Miss, before + 1),
                "{case}"
            );
            // Not compared with the first compile's bytes: with the debug flags a test build
            // passes, fxc's output differs from one compile to the next.
            assert_eq!(read_entry(&path).as_ref(), Some(&again), "{case}: replaced");
            assert_eq!(
                compile(&folder, &key, &calls),
                (again, Outcome::Hit),
                "{case}"
            );
        }
    }

    #[test]
    fn different_flags_or_source_give_different_entries() {
        let folder = Folder::new();
        let source = frost();
        let edited = format!("{source}\n// edited\n");
        let flags = shader_resources::compile_flags();
        let calls = Cell::new(0);
        let keys = [
            key(&source, flags),
            key(&source, flags ^ 1),
            key(&edited, flags),
        ];
        let digests = keys.iter().map(EntryKey::digest).collect::<Vec<_>>();
        assert!(digests[0] != digests[1] && digests[0] != digests[2] && digests[1] != digests[2]);
        for key in &keys {
            assert_eq!(compile(&folder, key, &calls).1, Outcome::Miss);
        }
        assert_eq!(calls.get(), 3);
        assert_eq!(folder.entries().len(), 3);
        let other = EntryKey {
            target: "ps_5_0\0",
            ..key(&source, flags)
        };
        let newer = EntryKey {
            compiler: 2,
            ..key(&source, flags)
        };
        assert!(other.digest() != digests[0] && newer.digest() != digests[0]);
    }

    #[test]
    fn without_a_folder_nothing_is_read_or_written() {
        let calls = Cell::new(0);
        let (bytecode, outcome) = compile_in(None, MAX_FOLDER_BYTES, || {
            calls.set(calls.get() + 1);
            Ok(vec![1, 2, 3])
        })
        .unwrap();
        assert_eq!(
            (bytecode, outcome, calls.get()),
            (vec![1, 2, 3], Outcome::Off, 1)
        );
    }

    #[test]
    fn an_intact_entry_that_is_not_dxbc_compiles_again() {
        let folder = Folder::new();
        let source = frost();
        let key = key(&source, shader_resources::compile_flags());
        let path = folder.0.join(format!("{}.{EXTENSION}", key.digest()));
        write_entry(&folder.0, &path, b"not bytecode").unwrap();
        let calls = Cell::new(0);
        let (bytecode, outcome) = compile(&folder, &key, &calls);
        assert_eq!((outcome, calls.get()), (Outcome::Miss, 1));
        assert_eq!(read_entry(&path), Some(bytecode), "replaced");
    }

    #[test]
    fn a_failed_write_still_returns_the_bytecode() {
        let folder = Folder::new();
        // A file where the folder should be: creating the folder fails.
        let blocked = folder.0.join("blocked");
        fs::write(&blocked, b"").unwrap();
        let key = key("unused", 0);
        let (bytecode, outcome) = compile_in(Some((&blocked, &key)), MAX_FOLDER_BYTES, || {
            Ok(b"DXBC compiled".to_vec())
        })
        .unwrap();
        assert_eq!(
            (bytecode, outcome),
            (b"DXBC compiled".to_vec(), Outcome::Miss)
        );
        assert_eq!(folder.entries(), vec![blocked]);
    }

    #[test]
    fn a_failed_compile_writes_nothing() {
        let folder = Folder::new();
        let key = key("not hlsl", 0);
        let result = compile_in(Some((&folder.0, &key)), MAX_FOLDER_BYTES, || {
            anyhow::bail!("fxc failed")
        });
        assert!(result.is_err());
        assert!(folder.entries().is_empty());
    }

    #[test]
    fn a_full_folder_loses_its_oldest_entries_first() {
        let folder = Folder::new();
        let epoch = SystemTime::now() - Duration::from_secs(3600);
        // Five 100-byte entries, oldest first, and files that are not entries.
        for index in 0..5u64 {
            let path = folder.0.join(entry_name(index));
            fs::write(&path, [0u8; 100]).unwrap();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(epoch + Duration::from_secs(index * 60))
                .unwrap();
        }
        fs::write(folder.0.join("other.bin"), [0u8; 1000]).unwrap();
        // Another program's DXBC: neither counted nor removed.
        let foreign = folder.0.join("other.dxbc");
        fs::write(&foreign, [0u8; 1000]).unwrap();
        File::options()
            .write(true)
            .open(&foreign)
            .unwrap()
            .set_modified(epoch - Duration::from_secs(60))
            .unwrap();

        evict(&folder.0, 500);
        assert_eq!(folder.entries().len(), 7, "at the cap, nothing goes");

        evict(&folder.0, 250);
        assert_eq!(
            folder.names(),
            [
                entry_name(3),
                entry_name(4),
                "other.bin".into(),
                "other.dxbc".into()
            ]
        );
    }

    #[test]
    fn entry_names_are_the_digest_and_the_extension() {
        let source = "source";
        assert!(is_entry_name(&format!("{}.dxbc", key(source, 0).digest())));
        assert!(is_entry_name(&entry_name(0)));
        for name in [
            "other.dxbc",
            ".dxbc",
            &format!("{}.dxbc", "A".repeat(64)),
            &format!("{}.dxbc", "a".repeat(63)),
            &format!("{}.dxbc", "a".repeat(65)),
            &format!("{}.dxbc.part", "a".repeat(64)),
            &format!("{}dxbc", "a".repeat(64)),
        ] {
            assert!(!is_entry_name(name), "{name}");
        }
    }

    #[test]
    fn a_day_old_staging_file_goes_and_a_fresh_one_stays() {
        let folder = Folder::new();
        let write_aged = |name: &str, age: Duration| {
            let path = folder.0.join(name);
            fs::write(&path, [0u8; 100]).unwrap();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(SystemTime::now() - age)
                .unwrap();
        };
        let hour = Duration::from_secs(3600);
        // Left by a writer that died before the rename.
        write_aged(".1234-0.part", STALE_TEMPORARY + hour);
        // Another process mid-write, and one not yet a day old.
        write_aged(".1234-1.part", Duration::from_secs(1));
        write_aged(".5678-0.part", STALE_TEMPORARY - hour);
        // As old, but not names this module makes.
        for name in [
            "old.part",
            ".1234.part",
            ".1234-x.part",
            ".-0.part",
            "1234-0.part",
            ".1234-0.part.bak",
        ] {
            write_aged(name, STALE_TEMPORARY * 2);
        }

        // Far under the cap: the sweep does not wait for a full folder.
        evict(&folder.0, MAX_FOLDER_BYTES);
        assert_eq!(
            folder.names(),
            [
                ".-0.part",
                ".1234-0.part.bak",
                ".1234-1.part",
                ".1234-x.part",
                ".1234.part",
                ".5678-0.part",
                "1234-0.part",
                "old.part",
            ]
        );
    }

    #[test]
    fn staging_files_do_not_count_towards_the_cap() {
        let folder = Folder::new();
        fs::write(folder.0.join(entry_name(0)), [0u8; 100]).unwrap();
        fs::write(folder.0.join(".1234-0.part"), [0u8; 1000]).unwrap();
        evict(&folder.0, 100);
        assert_eq!(
            folder.entries().len(),
            2,
            "an entry at the cap and a fresh staging file stay"
        );
    }

    #[test]
    fn a_write_over_the_cap_keeps_the_new_entry() {
        let folder = Folder::new();
        let old = folder.0.join(entry_name(0));
        fs::write(&old, [0u8; 100]).unwrap();
        File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(3600))
            .unwrap();
        let key = key("source", 0);
        let bytecode = [DXBC_MAGIC, &[7u8; 60]].concat();
        let (_, outcome) =
            compile_in(Some((&folder.0, &key)), 150, || Ok(bytecode.clone())).unwrap();
        assert_eq!(outcome, Outcome::Miss);
        let entries = folder.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(read_entry(&entries[0]), Some(bytecode));
    }
}
