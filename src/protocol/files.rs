//! Check both names and file identities. A hard link can have a completely
//! unrelated canonical path. Never truncate as part of opening a file.
use super::*;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind};

#[derive(Default)]
pub(super) struct Files {
    inputs: BTreeMap<PathBuf, Option<Identity>>,
    outputs: BTreeMap<PathBuf, (bool, At)>,
}

pub(super) type Writers = BTreeMap<PathBuf, (At, BufWriter<File>)>;

#[cfg(unix)]
type Identity = (u64, u64);

#[cfg(unix)]
fn key(metadata: &std::fs::Metadata) -> Identity {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

#[cfg(unix)]
fn identify(file: &File) -> io::Result<Identity> {
    file.metadata().map(|m| key(&m))
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Identity {
    volume_serial_number: u64,
    file_id: [u8; 16],
}

// The corresponding Windows MetadataExt methods are unstable on the MSRV.
// FILE_ID_INFO identifies the file on the volume, including on ReFS.
#[cfg(windows)]
fn identify(file: &File) -> io::Result<Identity> {
    use std::os::windows::io::{AsRawHandle, RawHandle};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            info: *mut Identity,
            bytes: u32,
        ) -> i32;
    }
    const FILE_ID_INFO: i32 = 18;
    let mut id = Identity::default();
    // SAFETY: the live File owns the handle. Class FileIdInfo writes
    // FILE_ID_INFO to our matching repr(C) buffer of the supplied size.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ID_INFO,
            &mut id,
            size_of::<Identity>() as u32,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(id)
    }
}

#[cfg(not(any(unix, windows)))]
type Identity = ();

fn existing(path: &Path) -> Result<Option<Identity>> {
    #[cfg(unix)]
    let result = path.metadata().map(|m| key(&m));
    #[cfg(windows)]
    let result = File::open(path).and_then(|f| identify(&f));
    #[cfg(not(any(unix, windows)))]
    let result = path.metadata().map(|_| ());
    match result {
        Ok(id) => Ok(Some(id)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => invalid(format!("{}: {e}", path.display())),
    }
}

impl Files {
    pub fn input(&mut self, path: &Path) -> Result<()> {
        let path = path
            .canonicalize()
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        self.inputs.insert(path.clone(), existing(&path)?);
        Ok(())
    }

    pub fn output(&mut self, path: &Path, xyz: bool, at: At) -> Result<PathBuf> {
        let name = path
            .file_name()
            .ok_or_else(|| Error("expected output filename".into()))?;
        let parent = path
            .parent()
            .unwrap()
            .canonicalize()
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let resolved = match path.canonicalize() {
            Ok(p) => p,
            Err(e) if e.kind() == ErrorKind::NotFound && path.symlink_metadata().is_err() => {
                parent.join(name)
            }
            Err(e) => return invalid(format!("{}: {e}", path.display())),
        };
        if resolved.is_dir() {
            return invalid(format!("output is a directory: {}", path.display()));
        }
        let (first, _) = self.outputs.entry(resolved.clone()).or_insert((xyz, at));
        if *first != xyz {
            return invalid("cannot mix XYZ and tabular data in one file");
        }
        Ok(resolved)
    }

    // Remember both the inputs read by the compiler and any replacements
    // at those names when a compiled protocol is reused.
    fn protected(&self, path: &Path, id: Option<Identity>) -> Result<()> {
        for (input, &saved) in &self.inputs {
            if path == input || id.is_some() && (saved == id || existing(input)? == id) {
                return invalid(format!(
                    "output {} would overwrite input {}",
                    path.display(),
                    input.display()
                ));
            }
        }
        Ok(())
    }

    pub fn check(&self) -> Result<()> {
        let mut seen: BTreeMap<Identity, &Path> = BTreeMap::new();
        for (path, &(_, at)) in &self.outputs {
            let id = existing(path).map_err(|e| at.error(e))?;
            self.protected(path, id).map_err(|e| at.error(e))?;
            if let Some(id) = id
                && let Some(other) = seen.insert(id, path)
            {
                return Err(at.error(format!(
                    "conflicting outputs {} and {} name the same file",
                    other.display(),
                    path.display()
                )));
            }
        }
        Ok(())
    }

    pub fn open(&self, path: &Path, writers: &Writers) -> Result<File> {
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(false);
        #[cfg(not(any(unix, windows)))]
        options.create_new(true);
        let file = options
            .open(path)
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        #[cfg(any(unix, windows))]
        {
            let id = identify(&file)?;
            self.protected(path, Some(id))?;
            for other in self.outputs.keys().filter(|p| p.as_path() != path) {
                let active = writers
                    .get(other)
                    .map(|(_, w)| identify(w.get_ref()))
                    .transpose()?;
                if existing(other)? == Some(id) || active == Some(id) {
                    return invalid(format!(
                        "conflicting outputs {} and {} name the same file",
                        other.display(),
                        path.display()
                    ));
                }
            }
            if file.metadata()?.is_file() {
                file.set_len(0)
                    .map_err(|e| Error(format!("{}: {e}", path.display())))?;
            }
        }
        Ok(file)
    }
}
