"""
A video with its sound replaced, the picture copied as it is.

ComfyUI's own way, Get Video Components then Create Video, decodes every frame
to float32 first: 25 MB a frame at 1080p, so a four-minute clip asks for
160 GB. Here the picture's packets are copied straight across (no decode, no
quality loss), and only the new sound is encoded.

A picture MP4 cannot carry (ProRes, a webm's VP8) is re-encoded to H.264 one
frame at a time, which still never holds more than a frame.
"""
import av
import numpy as np
import soundfile as sf

# What an MP4 carries and a browser plays, copied as it is.
COPYABLE = {"h264", "hevc", "av1", "vp9", "mpeg4"}
# Bitrates for the audio encoders the node may ask for.
AUDIO_CODECS = {"aac": 192_000, "libmp3lame": 192_000, "libopus": 160_000}


def _audio_packets(out, audio_path, codec):
    """Encodes the whole sound up front: a few MB, and it lets the packets be
    interleaved with the picture's by time below."""
    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)  # [T, C]
    channels = min(data.shape[1], 2)
    data = data[:, :channels]
    rate = sr
    if codec == "libopus" and sr not in (8000, 12000, 16000, 24000, 48000):
        rate = 48000
    stream = out.add_stream(codec, rate=rate, layout="stereo" if channels == 2 else "mono")
    stream.bit_rate = AUDIO_CODECS[codec]
    resampler = av.AudioResampler(format=stream.codec_context.format.name, layout=stream.layout.name, rate=rate)
    frame_size = stream.codec_context.frame_size or 1024
    packets = []
    planar = np.ascontiguousarray(data.T)  # [C, T]
    pts = 0
    for start in range(0, planar.shape[1], frame_size * 8):
        chunk = planar[:, start : start + frame_size * 8]
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo" if channels == 2 else "mono")
        frame.sample_rate = sr
        frame.pts = pts
        pts += chunk.shape[1]
        for f in resampler.resample(frame):
            packets.extend(stream.encode(f))
    for f in resampler.resample(None):
        packets.extend(stream.encode(f))
    packets.extend(stream.encode(None))
    return stream, [p for p in packets if p.dts is not None]


def _time(packet):
    return float(packet.dts * packet.time_base)


def replace_sound(video_path, audio_path, output_path, audio_codec="aac", progress=None):
    with av.open(video_path) as src:
        if not src.streams.video:
            raise ValueError("The clip has no picture to put the sound on.")
        vin = src.streams.video[0]
        name = vin.codec_context.codec.canonical_name if vin.codec_context else None
        copy = name in COPYABLE
        with av.open(output_path, "w", format="mp4", options={"movflags": "+faststart"}) as out:
            if copy:
                vout = out.add_stream_from_template(template=vin, opaque=True)
            else:
                vout = out.add_stream("libx264", rate=vin.average_rate or 24)
                vout.width = vin.codec_context.width
                vout.height = vin.codec_context.height
                vout.pix_fmt = "yuv420p"
                vout.options = {"crf": "16", "preset": "medium"}
            astream, apackets = _audio_packets(out, audio_path, audio_codec)
            # Opens the H.264 encoder too, before the first packet writes the header.
            out.start_encoding()

            total = vin.frames or 0
            done = 0
            ai = 0

            def flush_audio(until):
                nonlocal ai
                while ai < len(apackets) and (until is None or _time(apackets[ai]) <= until):
                    apackets[ai].stream = astream
                    out.mux(apackets[ai])
                    ai += 1

            if copy:
                for packet in src.demux(vin):
                    if packet.dts is None:
                        continue
                    flush_audio(_time(packet))
                    packet.stream = vout
                    out.mux(packet)
                    done += 1
                    if progress and total and done % 240 == 0:
                        progress(done, total)
            else:
                for frame in src.decode(vin):
                    flush_audio(float(frame.time or 0))
                    frame = frame.reformat(format="yuv420p")
                    frame.pts = done
                    frame.time_base = vout.codec_context.time_base
                    out.mux(vout.encode(frame))
                    done += 1
                    if progress and total and done % 240 == 0:
                        progress(done, total)
                out.mux(vout.encode(None))
            flush_audio(None)
    return {"copied": copy, "frames": done, "audio_codec": audio_codec}
