//! Optional real D3D12 pixel test. Run separately in a fresh process with
//! LARP_NVPROFILE=0 and the two local, trusted model directories configured.
//! The scene is procedural. This needs neither a window nor a game.
use super::{View, ngx::Backend};
use crate::dlssfg::{Camera, texture};
use crate::host::transition;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
use windows::core::Interface;

const W: u32 = 1280;
const H: u32 = 720;
const SW: u32 = W / 2;
const SH: u32 = H / 2;
const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const WRITE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
const SRC: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;

fn view() -> View {
    // Use the game's axes and a translated camera, exercising both the
    // actual prediction transform and conversion to NGX's f32 matrices.
    let camera = Camera {
        matrix: [
            [1., 0., 0., 0.],
            [0., 0., 1., 0.],
            [0., -1., 0., 0.],
            [-1110., -1020., 4., 1.],
        ],
        near: 0.1,
        far: 1000.0,
        fov_degrees: 62.,
        aspect: W as f32 / H as f32,
    };
    View::of(
        &camera,
        [camera.near, camera.far],
        camera.fov_degrees.to_radians(),
        true,
    )
    .unwrap()
}

fn tex(w: u32, h: u32, fmt: DXGI_FORMAT, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    texture(
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w.into(),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        state,
    )
    .unwrap()
}

fn staging(device: &ID3D12Device, size: u32, upload: bool) -> ID3D12Resource {
    let (kind, state) = if upload {
        (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
    } else {
        (D3D12_HEAP_TYPE_READBACK, DEST)
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.into(),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut result = None;
    // SAFETY: valid D3D12 buffer description and out pointer.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut result)
    }
    .unwrap();
    result.unwrap()
}

fn locations(
    tex: &ID3D12Resource,
    buf: &ID3D12Resource,
) -> (D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION) {
    // SAFETY: live texture; both locations borrow from the test for the recording.
    unsafe {
        let d = tex.GetDesc();
        let pitch = d.Width as u32 * 4;
        assert_eq!(pitch % 256, 0);
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: d.Format,
                Width: d.Width as u32,
                Height: d.Height,
                Depth: 1,
                RowPitch: pitch,
            },
        };
        (
            D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            },
            D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buf),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            },
        )
    }
}

fn upload(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    target: &ID3D12Resource,
    words: &[u32],
) -> ID3D12Resource {
    let buffer = staging(device, std::mem::size_of_val(words) as u32, true);
    let (dest, src) = locations(target, &buffer);
    // SAFETY: the buffer is sized to the slice, both images use 4 bytes per pixel,
    // the caller retains both until the queue fence completes.
    unsafe {
        let mut ptr = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::copy_nonoverlapping(words.as_ptr(), ptr.cast(), words.len());
        buffer.Unmap(0, None);
        list.CopyTextureRegion(&dest, 0, 0, 0, &src, None);
        list.ResourceBarrier(&[transition(target, DEST, READ)]);
    }
    buffer
}

fn submit(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, queue: &ID3D12CommandQueue) {
    // SAFETY: direct queue, matching single direct list. The signal orders
    // readback and every release after its last use on the GPU.
    unsafe {
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        let start = Instant::now();
        while fence.GetCompletedValue() == 0 {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "D3D12 fence timed out"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        device.GetDeviceRemovedReason().unwrap();
    }
}

fn center(buffer: &ID3D12Resource, mask: u32) -> [f32; 2] {
    // SAFETY: the caller waited for the fence. Copy the pixels before unmap.
    let data = unsafe {
        let mut ptr = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut ptr)).unwrap();
        let data = std::slice::from_raw_parts(ptr.cast::<u32>(), (W * H) as usize).to_vec();
        buffer.Unmap(0, None);
        data
    };
    let mut total = [0u32; 2];
    let mut count = 0;
    for y in H / 4..H * 3 / 4 {
        for x in W / 4..W * 3 / 4 {
            if data[(y * W + x) as usize] & mask > mask / 2 {
                total[0] += x;
                total[1] += y;
                count += 1;
            }
        }
    }
    assert!((950..=1100).contains(&count), "bad marker size: {count}");
    total.map(|v| v as f32 / count as f32)
}

#[test]
#[ignore = "requires a compatible NVIDIA GPU and a local signed Late Warp runtime"]
fn actual_reprojection_moves_the_scene_opposite_to_view_motion() {
    assert_eq!(std::env::var("LARP_NVPROFILE").as_deref(), Ok("0"));
    assert!(
        super::model_folder().is_some(),
        "Set LARP_FRAME_WARP=1 and LARP_LATEWARP_PATH"
    );
    println!("NGX {}", crate::dlss::prepare().unwrap());
    let device = &crate::host::host().unwrap().device;
    for (format, mask) in [
        (DXGI_FORMAT_R8G8B8A8_UNORM, 255),
        (DXGI_FORMAT_R10G10B10A2_UNORM, 1023),
    ] {
        prove_direction(device, format, mask);
    }
}

fn prove_direction(device: &ID3D12Device, format: DXGI_FORMAT, mask: u32) {
    let mut backend = Backend::new().unwrap();
    let color = tex(W, H, format, DEST);
    let depth = tex(SW, SH, DXGI_FORMAT_R32_FLOAT, DEST);
    let output = tex(W, H, format, WRITE);
    let readback = staging(device, W * H * 4, false);
    let src: Vec<_> = (0..W * H)
        .map(|i| {
            if (W / 2 - 16..W / 2 + 16).contains(&(i % W))
                && (H / 2 - 16..H / 2 + 16).contains(&(i / W))
            {
                0xffff_ffff
            } else {
                0xc000_0000
            }
        })
        .collect();
    // SAFETY: standard direct command list with one recording at a time.
    let queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let source = view();
    for (n, turn) in [
        [0., 0.],
        [0.015, 0.],
        [-0.015, 0.],
        [0., 0.015],
        [0., -0.015],
        [0., 0.],
    ]
    .into_iter()
    .enumerate()
    {
        // SAFETY: the allocator and list remain live through submit and wait.
        let (alloc, list) = unsafe {
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            (alloc, list)
        };
        let uploads = (n == 0).then(|| {
            [
                upload(device, &list, &color, &src),
                upload(
                    device,
                    &list,
                    &depth,
                    &vec![0.05f32.to_bits(); (SW * SH) as usize],
                ),
            ]
        });
        backend
            .evaluate(
                &list,
                &color,
                &depth,
                &output,
                [W, H],
                [SW, SH],
                true,
                &super::pose::rotate(&source, turn),
                &source,
            )
            .unwrap();
        let (from, to) = locations(&output, &readback);
        // SAFETY: both resources remain live through the fence.
        unsafe {
            list.ResourceBarrier(&[transition(&output, WRITE, SRC)]);
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.ResourceBarrier(&[transition(&output, SRC, WRITE)]);
        }
        submit(device, &list, &queue);
        drop((alloc, uploads));
        let measured = center(&readback, mask);
        let expected = [
            (W as f64 - 1.) * 0.5 - W as f64 * 0.5 * turn[0].tan() * source.to_clip[0][0],
            (H as f64 - 1.) * 0.5 + H as f64 * 0.5 * turn[1].tan() * source.to_clip[1][1],
        ];
        println!(
            "Late Warp format={} rotation={turn:?} measured={measured:?} expected={expected:?}",
            format.0
        );
        for i in 0..2 {
            assert!(
                (f64::from(measured[i]) - expected[i]).abs() < 1.25,
                "unexpected marker position"
            );
        }
    }
}
