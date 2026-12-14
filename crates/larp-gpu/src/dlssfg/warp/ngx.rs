//! Direct D3D12 NGX Late Warp parameter binding, adapted from skuza-oss/vodka
//! v0.7.0, crates/larp-gpu/src/framewarp.rs (GPL-3.0-or-later).
//! Kept separate from DLSS-G. A feature lives until its last queue fence.
use super::View;
use crate::dlss::{self, Map, Params, succeeded};
use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D12::{ID3D12GraphicsCommandList, ID3D12Resource};
use windows::core::Interface;

const LATE_WARP: i32 = 15;

pub(super) struct Backend {
    params: *mut Params,
    handle: *mut c_void,
    frame_id: u32,
    size: [u32; 2],
    matrices: [[f32; 16]; 4],
}

// SAFETY: the owner serializes access and NGX calls also hold the DLSS lock.
unsafe impl Send for Backend {}

impl Backend {
    pub(super) fn new() -> Result<Self, String> {
        let ngx = dlss::ngx().ok_or("NGX not initialized")?;
        let _lock = dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: the export writes to our out pointer.
        let result = unsafe { (ngx.allocate)(&mut params) };
        if !succeeded(result) || params.is_null() {
            return Err(format!("Late Warp AllocateParameters returned {result:#x}"));
        }
        Ok(Self {
            params,
            handle: std::ptr::null_mut(),
            frame_id: 0,
            size: [0, 0],
            matrices: [[0.; 16]; 4],
        })
    }

    /// The caller owns a recording direct list. Both inputs are readable by
    /// compute and the output is a UAV. Resources are retained until the fence.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
    ) -> Result<(), String> {
        let ngx = dlss::ngx().ok_or("NGX not initialized")?;
        let _lock = dlss::lock();
        let map = Map {
            params: self.params,
            layout: ngx.layout,
        };
        if self.handle.is_null() {
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: a live direct list, allocated map and valid out pointer.
            let r = unsafe { (ngx.create)(list.as_raw(), LATE_WARP, self.params, &mut handle) };
            if !succeeded(r) || handle.is_null() {
                return Err(format!("Late Warp CreateFeature returned {r:#x}"));
            }
            self.handle = handle;
            self.size = out_size;
        }
        if self.size != out_size {
            return Err("output size changed before Late Warp was retired".into());
        }
        for (dst, src) in self.matrices.iter_mut().zip([
            &target.from_world,
            &target.to_clip,
            &rendered.from_world,
            &rendered.to_clip,
        ]) {
            for (v, &entry) in dst.iter_mut().zip(src.as_flattened()) {
                *v = entry as f32;
            }
        }

        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        map.set_resource(c"Latewarp.MatrixBuffer", std::ptr::null_mut());

        map.set_pointer(
            c"Latewarp.WorldToViewMatrix",
            self.matrices[0].as_mut_ptr().cast(),
        );
        map.set_pointer(
            c"Latewarp.ViewToClipMatrix",
            self.matrices[1].as_mut_ptr().cast(),
        );
        map.set_pointer(
            c"Latewarp.PrevRenderedWorldToViewMatrix",
            self.matrices[2].as_mut_ptr().cast(),
        );
        map.set_pointer(
            c"Latewarp.PrevRenderedViewToClipMatrix",
            self.matrices[3].as_mut_ptr().cast(),
        );

        let set_rect = |bx: &std::ffi::CStr,
                        by: &std::ffi::CStr,
                        bw: &std::ffi::CStr,
                        bh: &std::ffi::CStr,
                        w: u32,
                        h: u32| {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        };
        set_rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size[0],
            depth_size[1],
        );

        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);
        // SAFETY: all pointers remain valid throughout the synchronous call.
        let r =
            unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !succeeded(r) {
            return Err(format!("Late Warp EvaluateFeature returned {r:#x}"));
        }
        Ok(())
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        if let Some(ngx) = dlss::ngx() {
            let _lock = dlss::lock();
            // SAFETY: one release per successful creation, after the last use.
            unsafe {
                if !self.handle.is_null() {
                    (ngx.release)(self.handle);
                }
                (ngx.destroy)(self.params);
            }
        }
    }
}
