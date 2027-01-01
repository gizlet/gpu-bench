//! What the system around a driver has for extensions that are about more than
//! the GPU: memory that devices share, a compositor, an X server.

use super::extensions::UNKNOWN;
use std::ffi::{c_char, c_void, CStr, CString};

/// Something of a library that only the library itself knows.
pub type Object = *mut c_void;

/// A command or a variable of a library that may not be there.
pub unsafe fn from_library<F: Copy>(library: &CStr, name: &CStr) -> Option<F> {
    let handle = libc::dlopen(library.as_ptr(), libc::RTLD_NOW);
    if handle.is_null() {
        return None;
    }
    let p = libc::dlsym(handle, name.as_ptr());
    (!p.is_null()).then(|| std::mem::transmute_copy(&p))
}

/// The connections stay open until the process ends, which is soon.
unsafe fn connected(library: &CStr, connect: &CStr, whom: &str) -> Result<Object, String> {
    let connect = from_library::<unsafe extern "C" fn(*const c_char) -> Object>(library, connect);
    let connection = connect.map_or(std::ptr::null_mut(), |connect| connect(std::ptr::null()));
    if connection.is_null() {
        return Err(format!("{UNKNOWN}there is no {whom}"));
    }
    Ok(connection)
}

pub const WAYLAND: &CStr = c"libwayland-client.so.0";

/// A `wl_display`.
pub fn compositor() -> Result<Object, String> {
    unsafe { connected(WAYLAND, c"wl_display_connect", "compositor") }
}

pub const XLIB: &CStr = c"libX11.so.6";

/// A `Display` of Xlib.
pub fn x_server() -> Result<Object, String> {
    unsafe { connected(XLIB, c"XOpenDisplay", "X server") }
}

pub const XCB: &CStr = c"libxcb.so.1";

/// An `xcb_connection_t`. It is never null, but may know of an error.
pub fn x_connection() -> Result<Object, String> {
    type Connect = unsafe extern "C" fn(*const c_char, *mut i32) -> Object;
    let connection = unsafe {
        let connect = from_library::<Connect>(XCB, c"xcb_connect");
        let failed = from_library::<unsafe extern "C" fn(Object) -> i32>(XCB, c"xcb_connection_has_error");
        connect.zip(failed).and_then(|(connect, failed)| {
            let connection = connect(std::ptr::null(), std::ptr::null_mut());
            (failed(connection) == 0).then_some(connection)
        })
    };
    connection.ok_or(format!("{UNKNOWN}there is no X server"))
}

/// A `gbm_device` of the first GPU that can draw.
pub fn buffer_manager() -> Result<Object, String> {
    let create = unsafe { from_library::<unsafe extern "C" fn(i32) -> Object>(c"libgbm.so.1", c"gbm_create_device") };
    let device = create.and_then(|create| {
        (128..136).find_map(|n| unsafe {
            let path = CString::new(format!("/dev/dri/renderD{n}")).unwrap();
            let file = libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
            let device = if file < 0 { std::ptr::null_mut() } else { create(file) };
            (!device.is_null()).then_some(device)
        })
    });
    device.ok_or(format!("{UNKNOWN}there is no library that hands out buffers of a GPU"))
}

// ---- Memory in files ----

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

/// Green pixels in memory that does not come from a driver of the GPU, so that
/// a driver can show that it takes in the memory of others.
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
