//! File output that never leaves partial contents at the requested path.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};

/// Writes a temporary file beside `path` and renames it when it is complete. After an error
/// or an interruption, `path` keeps its previous contents or stays absent.
///
/// Links, devices and pipes are written in place, because a rename would replace them.
/// Nothing is synced, so a power failure can still lose the file.
pub(crate) fn replace_file<T>(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<T>,
) -> io::Result<T> {
    let fill = |file: File| -> io::Result<T> {
        let mut writer = BufWriter::new(file);
        let value = write(&mut writer)?;
        writer.flush()?;
        Ok(value)
    };
    let permissions = match fs::symlink_metadata(path) {
        Ok(old) if old.is_file() => {
            // A rename would also replace a write-protected file.
            OpenOptions::new().write(true).open(path)?;
            Some(old.permissions())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        _ => return fill(File::create(path)?),
    };
    let (temp, file) = match create_beside(path) {
        // A read-only directory or /dev/fd accepts no new files, but the old one is writable.
        Err(e) if permissions.is_some() && e.kind() != ErrorKind::StorageFull => {
            return fill(File::create(path)?);
        }
        created => created?,
    };
    let result = copy_permissions(&file, permissions)
        .and_then(|()| fill(file))
        .and_then(|value| fs::rename(&temp, path).map(|()| value));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Opens a file that no other thread or process is writing.
fn create_beside(path: &Path) -> io::Result<(PathBuf, File)> {
    let mut id = 0u32;
    loop {
        let temp = path.with_file_name(format!(".symplect3d-{id}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Err(e) if e.kind() == ErrorKind::AlreadyExists => id += 1,
            created => return created.map(|file| (temp, file)),
        }
    }
}

fn copy_permissions(file: &File, from: Option<fs::Permissions>) -> io::Result<()> {
    match from {
        Some(old) if file.metadata()?.permissions() != old => file.set_permissions(old),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    #[test]
    fn links_modes_and_write_protection_are_respected() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = Scratch::new("modes");
        let [file, link] = ["file", "link"].map(|name| dir.0.join(name));
        let set_mode = |path: &Path, mode| {
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        };
        put(&file, b"old").unwrap();
        set_mode(&file, 0o640);
        put(&file, b"new").unwrap();
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o640
        );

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
