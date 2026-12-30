use super::events::{Failure, Reason};
use crate::mov_end;
use crate::spatial_video::path_to_cstring;
use std::fs;
use std::io::{self, ErrorKind};
use std::os::raw::{c_char, c_int, c_uint};
use std::path::{Path, PathBuf};

const RENAME_EXCL: c_uint = 4;

extern "C" {
    fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
}

pub fn rename_without_replacing(from: &Path, to: &Path) -> io::Result<()> {
    let invalid = |error| io::Error::new(ErrorKind::InvalidInput, error);
    let (from, to) = (
        path_to_cstring(from).map_err(invalid)?,
        path_to_cstring(to).map_err(invalid)?,
    );
    match unsafe { renamex_np(from.as_ptr(), to.as_ptr(), RENAME_EXCL) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

pub struct Scratch {
    video: PathBuf,
}

impl Scratch {
    pub fn new(work_dir: &Path) -> Self {
        Self {
            video: work_dir.join(format!("sm-{}.mov", std::process::id())),
        }
    }

    pub fn video(&self) -> &Path {
        &self.video
    }

    pub fn audio(&self) -> PathBuf {
        self.video.with_extension("audio.mov")
    }

    fn files(&self) -> [PathBuf; 3] {
        [self.video.clone(), mov_end::copy_path(&self.video), self.audio()]
    }

    pub fn video_bytes(&self) -> u64 {
        fs::metadata(&self.video).map_or(0, |file| file.len())
    }

    pub fn bytes(&self) -> u64 {
        self.files()
            .iter()
            .filter_map(|path| fs::metadata(path).ok())
            .map(|file| file.len())
            .sum()
    }

    pub fn publish(self, output: &Path) -> Result<(), Failure> {
        rename_without_replacing(&self.video, output).map_err(|error| match error.kind() {
            ErrorKind::AlreadyExists => Failure::new(Reason::OutputExists, "output exists"),
            _ => Failure::new(Reason::FilesystemError, format!("output: {error}")),
        })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for path in self.files() {
            match fs::remove_file(&path) {
                Err(error) if error.kind() != ErrorKind::NotFound => {
                    eprintln!("cannot remove a work file: {error}");
                }
                _ => {}
            }
        }
    }
}
