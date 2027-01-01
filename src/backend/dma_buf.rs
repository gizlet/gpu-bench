//! Memory in files that devices share. What the system hands out itself has a
//! green picture, so that a driver can show that it takes in the memory of others.

use super::extensions::UNKNOWN;
use std::ffi::CString;

/// The memory of a picture: what its pixels are called, how they are laid out, and where they lie.
pub struct Exported {
    pub fourcc: i32,
    pub modifier: u64,
    pub fd: i32,
    pub stride: i32,
    pub offset: i32,
}

/// Side length of the picture.
const SIDE: usize = 16;

/// Green pixels in memory that does not come from a driver of the GPU.
pub fn system_memory() -> Result<Exported, String> {
    dumb_buffer().or_else(heap_memory).ok_or(format!("{UNKNOWN}this system hands out no memory that could be shared"))
}

/// Writes green pixels to an address, and forgets it again.
unsafe fn write_green(fd: i32, offset: i64, size: usize, stride: usize) -> Option<()> {
    let p = libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, offset);
    if p == libc::MAP_FAILED {
        return None;
    }
    for y in 0..SIDE {
        for x in 0..SIDE {
            p.cast::<u8>().add(y * stride + x * 4).cast::<[u8; 4]>().write_volatile([0, 255, 0, 255]);
        }
    }
    libc::munmap(p, size);
    Some(())
}

/// DRM_FORMAT_ABGR8888: red lies in the first byte.
const AB24: i32 = 0x3432_4241;

/// A picture that a display controller could show.
fn dumb_buffer() -> Option<Exported> {
    #[repr(C)]
    #[derive(Default)]
    struct Create {
        height: u32,
        width: u32,
        bpp: u32,
        flags: u32,
        handle: u32,
        pitch: u32,
        size: u64,
    }
    (0..4).find_map(|card| unsafe {
        let path = CString::new(format!("/dev/dri/card{card}")).unwrap();
        let drm = libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
        if drm < 0 {
            return None;
        }
        let mut create = Create { height: SIDE as u32, width: SIDE as u32, bpp: 32, ..Create::default() };
        // DRM_IOCTL_MODE_CREATE_DUMB, DRM_IOCTL_MODE_MAP_DUMB and DRM_IOCTL_PRIME_HANDLE_TO_FD
        let made = libc::ioctl(drm, 0xC020_64B2_u32 as _, &raw mut create) == 0;
        let mut map = [u64::from(create.handle), 0];
        let mapped = made && libc::ioctl(drm, 0xC010_64B3_u32 as _, map.as_mut_ptr()) == 0;
        let filled = mapped && write_green(drm, map[1] as i64, create.size as usize, create.pitch as usize).is_some();
        let mut file = [create.handle as i32, libc::O_RDWR | libc::O_CLOEXEC, -1];
        let shared = filled && libc::ioctl(drm, 0xC00C_642D_u32 as _, file.as_mut_ptr()) == 0;
        libc::close(drm);
        shared.then_some(Exported { fourcc: AB24, modifier: 0, fd: file[2], stride: create.pitch as i32, offset: 0 })
    })
}

/// Memory that the kernel sets aside for devices.
fn heap_memory() -> Option<Exported> {
    unsafe {
        let heap = libc::open(c"/dev/dma_heap/system".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
        if heap < 0 {
            return None;
        }
        // The size, a file and its flags, and flags for the heap: DMA_HEAP_IOCTL_ALLOC
        let mut ask = [4096, u64::from((libc::O_RDWR | libc::O_CLOEXEC) as u32) << 32, 0];
        let made = libc::ioctl(heap, 0xC018_4800_u32 as _, ask.as_mut_ptr()) == 0;
        libc::close(heap);
        let fd = made.then_some(ask[1] as u32 as i32)?;
        // DMA_BUF_IOCTL_SYNC, before and after writing
        libc::ioctl(fd, 0x4008_6200, &2u64);
        let filled = write_green(fd, 0, 4096, 64).is_some();
        libc::ioctl(fd, 0x4008_6200, &6u64);
        filled.then_some(Exported { fourcc: AB24, modifier: 0, fd, stride: 64, offset: 0 })
    }
}
