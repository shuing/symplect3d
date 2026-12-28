//! File output that never leaves partial contents at the requested path.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Seek, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Writes a temporary file beside `path` and renames it when it is complete. After an error
/// or an interruption, `path` keeps its previous contents or stays absent.
///
/// It is written in place if a rename would replace a link or a device, separate hard links
/// or change the owner or the group, or if no rename is possible. A rename keeps the
/// permission bits but loses access control lists and extended attributes, which the standard
/// library cannot read. On Linux the group bits of a file with a list are the mask of the list,
/// so its group can gain access. Nothing is synced, so a power failure can still lose the file.
pub(crate) fn replace_file<T>(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&File>) -> io::Result<T>,
) -> io::Result<T> {
    let fill = |file: &File| -> io::Result<T> {
        let mut writer = BufWriter::new(file);
        let value = write(&mut writer)?;
        writer.flush()?;
        Ok(value)
    };
    let old = match fs::symlink_metadata(path) {
        Ok(old) if old.is_file() => {
            // A rename would also replace a write-protected file.
            OpenOptions::new().write(true).open(path)?;
            Some(old)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        _ => return fill(&File::create(path)?),
    };
    let Some((temp, file)) = create_beside(path, old.as_ref())? else {
        return fill(&File::create(path)?);
    };
    let result = fill(&file).and_then(|value| {
        let ready = old.map_or(Ok(()), |old| copy_permissions(&old, &file));
        match ready.and_then(|()| fs::rename(&temp, path)) {
            // NFS can report a rename that took place as failed. A copy would empty the file.
            Err(_) if is_at(&file, path) => {}
            // An access control list can forbid the rename but allow the writing.
            Err(e) if !out_of_space(&e) => {
                (&file).rewind()?;
                io::copy(&mut &file, &mut File::create(path)?)?;
                discard(&temp, &file);
            }
            renamed => renamed?,
        }
        Ok(value)
    });
    if result.is_err() {
        discard(&temp, &file);
    }
    result
}

/// Opens a file that no other thread or process is writing. Returns `None` if `old` has to be
/// written in place.
fn create_beside(path: &Path, old: Option<&Metadata>) -> io::Result<Option<(PathBuf, File)>> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(unix)]
    if old.is_some() {
        // Whoever opens the file before it gets the old permissions could read all of it.
        options.mode(0o600);
    }
    let mut id = 0u32;
    let (temp, file) = loop {
        let temp = path.with_file_name(format!(".symplect3d-{id}.tmp"));
        match options.open(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => id += 1,
            // A read-only directory or /dev/fd accepts no new files, but the old one is writable.
            Err(e) if old.is_some() && !out_of_space(&e) => return Ok(None),
            Err(e) => return Err(e),
        }
    };
    let fits = |old| file.metadata().is_ok_and(|new| can_replace(old, &new));
    if old.is_none_or(fits) {
        return Ok(Some((temp, file)));
    }
    discard(&temp, &file);
    Ok(None)
}

/// An access control list can forbid the removal as well, so this frees the space first.
fn discard(temp: &Path, file: &File) {
    let _ = file.set_len(0);
    let _ = fs::remove_file(temp);
}

/// After these errors, writing in place would empty the old file and then fail as well.
fn out_of_space(e: &io::Error) -> bool {
    matches!(e.kind(), ErrorKind::StorageFull | ErrorKind::QuotaExceeded)
}

/// Whether a rename keeps the owner, the group and all hard links.
#[cfg(unix)]
fn can_replace(old: &Metadata, new: &Metadata) -> bool {
    old.nlink() < 2 && (old.uid(), old.gid()) == (new.uid(), new.gid())
}

/// Whether `path` already names the open `file`.
#[cfg(unix)]
fn is_at(file: &File, path: &Path) -> bool {
    match (file.metadata(), fs::symlink_metadata(path)) {
        (Ok(a), Ok(b)) => (a.dev(), a.ino()) == (b.dev(), b.ino()),
        _ => false,
    }
}

/// The standard library cannot tell on this platform.
#[cfg(not(unix))]
fn is_at(_: &File, _: &Path) -> bool {
    false
}

/// Like a write in place, this drops the set-user-ID and set-group-ID bits.
#[cfg(unix)]
fn copy_permissions(old: &Metadata, file: &File) -> io::Result<()> {
    let mode = old.mode() & 0o777;
    if file.metadata()?.mode() & 0o777 == mode {
        return Ok(());
    }
    file.set_permissions(fs::Permissions::from_mode(mode))
}

/// The standard library cannot tell on this platform.
#[cfg(not(unix))]
fn can_replace(_: &Metadata, _: &Metadata) -> bool {
    true
}

/// Both files are writable, and there are no other permissions here.
#[cfg(not(unix))]
fn copy_permissions(_: &Metadata, _: &File) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::{chown, symlink};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let name = format!("symplect3d-output-{}-{name}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn names(&self) -> Vec<String> {
            let mut names: Vec<_> = fs::read_dir(&self.0)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn put(path: &Path, bytes: &[u8]) -> io::Result<()> {
        replace_file(path, |w| w.write_all(bytes))
    }

    #[test]
    fn a_failed_write_keeps_the_old_file_and_removes_the_temporary_one() {
        let dir = Scratch::new("failed");
        let fail = |name: &str| {
            replace_file(&dir.0.join(name), |w| {
                w.write_all(&[b'x'; 1 << 16])?;
                Err::<(), _>(io::Error::other("stopped"))
            })
            .unwrap_err()
        };
        assert_eq!(fail("file").to_string(), "stopped");
        assert!(dir.names().is_empty());
        put(&dir.0.join("file"), b"old").unwrap();
        fail("file");
        assert_eq!(fs::read(dir.0.join("file")).unwrap(), b"old");
        assert_eq!(dir.names(), ["file"]);
    }

    #[test]
    fn simultaneous_writers_leave_one_complete_file() {
        let dir = Scratch::new("simultaneous");
        let path = dir.0.join("file");
        for _ in 0..20 {
            std::thread::scope(|scope| {
                for id in 1..=4u8 {
                    let path = &path;
                    scope.spawn(move || put(path, &vec![id; 50_000 * usize::from(id)]).unwrap());
                }
            });
            let bytes = fs::read(&path).unwrap();
            assert_eq!(bytes.len(), 50_000 * usize::from(bytes[0]));
            assert!(bytes.iter().all(|&b| b == bytes[0]));
        }
        assert_eq!(dir.names(), ["file"]);
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().mode() & 0o7777
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_replacement_is_private_until_it_is_complete() {
        let dir = Scratch::new("private");
        let [file, plain] = ["file", "plain"].map(|name| dir.0.join(name));
        let mode_while_writing = || {
            replace_file(&file, |w| {
                w.write_all(b"contents")?;
                Ok(mode(&dir.0.join(".symplect3d-0.tmp")))
            })
            .unwrap()
        };
        File::create(&plain).unwrap();
        assert_eq!(mode_while_writing(), mode(&plain));
        assert_eq!(mode(&file), mode(&plain));
        // A write also clears the set-user-ID bit.
        set_mode(&file, 0o4644);
        assert_eq!(mode_while_writing(), 0o600);
        assert_eq!(mode(&file), 0o644);
    }

    #[cfg(unix)]
    #[test]
    fn a_rename_never_separates_hard_links_or_changes_the_group() {
        let dir = Scratch::new("in-place");
        let [file, link] = ["file", "link"].map(|name| dir.0.join(name));
        put(&file, b"old").unwrap();
        fs::hard_link(&file, &link).unwrap();
        put(&file, b"both names").unwrap();
        assert_eq!(fs::read(&link).unwrap(), b"both names");
        fs::remove_file(&link).unwrap();

        // The other groups of this user, and one that only the superuser can choose.
        let output = std::process::Command::new("id").arg("-G").output().unwrap();
        let groups = String::from_utf8(output.stdout).unwrap() + " 1";
        let usual = fs::metadata(&file).unwrap().gid();
        let changed = groups
            .split_whitespace()
            .map(|id| id.parse().unwrap())
            .find(|&id| id != usual && chown(&file, None, Some(id)).is_ok());
        put(&file, b"same group").unwrap();
        let group = fs::metadata(&file).unwrap().gid();
        assert_eq!(group, changed.unwrap_or(usual));
        assert_eq!(dir.names(), ["file"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_rename_reported_as_failed_keeps_the_new_file() {
        let dir = Scratch::new("reported");
        let file = dir.0.join("file");
        put(&file, b"a longer old file").unwrap();
        // The first rename takes the temporary file away, so the second one fails.
        replace_file(&file, |w| {
            w.write_all(b"new")?;
            fs::rename(dir.0.join(".symplect3d-0.tmp"), &file)
        })
        .unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"new");
        assert_eq!(dir.names(), ["file"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_refused_rename_still_updates_the_old_file() {
        let dir = Scratch::new("refused");
        let [file, moved] = ["file", "moved"].map(|name| dir.0.join(name));
        put(&file, b"a longer old file").unwrap();
        set_mode(&file, 0o640);
        // Access control lists differ between systems. Without its source, the rename fails too.
        replace_file(&file, |w| {
            w.write_all(b"new")?;
            fs::rename(dir.0.join(".symplect3d-0.tmp"), &moved)
        })
        .unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"new");
        assert_eq!(mode(&file), 0o640);
        assert!(fs::read(&moved).unwrap().is_empty());
        assert_eq!(dir.names(), ["file", "moved"]);
    }

    #[cfg(unix)]
    #[test]
    fn links_modes_and_write_protection_are_respected() {
        let dir = Scratch::new("modes");
        let [file, link] = ["file", "link"].map(|name| dir.0.join(name));
        put(&file, b"old").unwrap();
        set_mode(&file, 0o640);
        put(&file, b"new").unwrap();
        assert_eq!(mode(&file), 0o640);

        symlink("file", &link).unwrap();
        put(&link, b"through the link").unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::read(&file).unwrap(), b"through the link");

        // A writable file in a read-only directory. The superuser ignores both modes.
        set_mode(&dir.0, 0o555);
        put(&file, b"in place").unwrap();
        set_mode(&dir.0, 0o755);
        assert_eq!(fs::read(&file).unwrap(), b"in place");
        set_mode(&file, 0o444);
        let protected = OpenOptions::new().write(true).open(&file).is_err();
        assert_eq!(put(&file, b"overwritten").is_err(), protected);
        assert_eq!(dir.names(), ["file", "link"]);
    }
}
