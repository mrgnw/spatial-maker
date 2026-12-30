import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

let appendTimeoutSeconds = 30.0
let longestCountedWaitSeconds = 0.1
let movieTimeScale: CMTimeScale = 90000

@available(macOS 14.0, *)
final class SpatialVideoWriter {
	let writer: AVAssetWriter
	let videoInput: AVAssetWriterInput
	let adaptor: AVAssetWriterInputTaggedPixelBufferGroupAdaptor
	let width: Int
	let height: Int
	let pixelFormat: InputPixelFormat
	var frameIndex: Int64 = 0
	var lastTime: CMTime?
	var audio: AudioPassthrough?
	var latestStart: CMTime?

	init(
		outputURL: URL, audioSourceURL: URL?, width: Int, height: Int,
		pixelFormat: InputPixelFormat, projection: Projection, color: ColorTags, bitRate: Int64,
		spatial: SpatialMetadata
	) throws {
		precondition(width > 0 && height > 0)
		precondition(pixelFormat == .rgb8 || (width % 2 == 0 && height % 2 == 0))
		try? FileManager.default.removeItem(at: outputURL)
		writer = try AVAssetWriter(outputURL: outputURL, fileType: .mov)
		self.width = width
		self.height = height
		self.pixelFormat = pixelFormat

		var compression = try spatial.compressionProperties(projection: projection)
		if pixelFormat == .p010 {
			compression[kVTCompressionPropertyKey_ProfileLevel] = kVTProfileLevel_HEVC_Main10_AutoLevel
		}
		compression.merge(try color.compressionProperties()) { $1 }
		if bitRate > 0 {
			compression[kVTCompressionPropertyKey_AverageBitRate] = bitRate
		}

		videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
			AVVideoCodecKey: AVVideoCodecType.hevc,
			AVVideoWidthKey: width,
			AVVideoHeightKey: height,
			AVVideoCompressionPropertiesKey: compression,
		])
		videoInput.expectsMediaDataInRealTime = false
		videoInput.mediaTimeScale = movieTimeScale
		writer.movieTimeScale = movieTimeScale
		adaptor = AVAssetWriterInputTaggedPixelBufferGroupAdaptor(
			assetWriterInput: videoInput,
			sourcePixelBufferAttributes: [
				kCVPixelBufferPixelFormatTypeKey as String: pixelFormat.coreVideoType(fullRange: color.fullRange),
				kCVPixelBufferWidthKey as String: width,
				kCVPixelBufferHeightKey as String: height,
			]
		)
		guard writer.canAdd(videoInput) else { throw WriterError.setup("cannot add MV-HEVC video input") }
		writer.add(videoInput)

		if let audioSourceURL {
			audio = try AudioPassthrough(sourceURL: audioSourceURL, writer: writer)
		}

		guard writer.startWriting() else { throw WriterError.setup("startWriting: \(String(describing: writer.error))") }
	}

	func append(left: UnsafePointer<UInt8>, right: UnsafePointer<UInt8>, time: CMTime) throws {
		if let lastTime, time <= lastTime {
			throw WriterError.append("frame \(frameIndex): time \(time.seconds) s is not after \(lastTime.seconds) s")
		}
		let leftBuffer = try pixelBuffer(frame: left)
		let rightBuffer = try pixelBuffer(frame: right)
		let tagged = [
			CMTaggedBuffer(tags: [.stereoView(.leftEye), .videoLayerID(0)], pixelBuffer: leftBuffer),
			CMTaggedBuffer(tags: [.stereoView(.rightEye), .videoLayerID(1)], pixelBuffer: rightBuffer),
		]
		if lastTime == nil {
			let audioStart = audio?.read()
			writer.startSession(atSourceTime: [latestStart, audioStart, time].compactMap { $0 }.min()!)
			audio?.feed()
		}
		try waitUntilReady()
		guard adaptor.appendTaggedBuffers(tagged, withPresentationTime: time) else {
			throw WriterError.append("frame \(frameIndex): \(String(describing: writer.error))")
		}
		frameIndex += 1
		lastTime = time
	}

	func finish() throws {
		guard lastTime != nil else {
			writer.cancelWriting()
			throw WriterError.finish("no frames were appended")
		}
		videoInput.markAsFinished()
		audio?.waitUntilDone()
		let done = DispatchSemaphore(value: 0)
		writer.finishWriting { done.signal() }
		done.wait()
		guard writer.status == .completed else {
			throw WriterError.finish("\(writer.status.rawValue): \(String(describing: writer.error))")
		}
	}

	func cancel() {
		if lastTime != nil {
			videoInput.markAsFinished()
			audio?.cancel()
		}
		writer.cancelWriting()
	}

	private func waitUntilReady() throws {
		var waited = 0.0
		var checked = Date()
		while !videoInput.isReadyForMoreMediaData {
			guard writer.status == .writing else { throw WriterError.append("writer stopped: \(String(describing: writer.error))") }
			guard waited < appendTimeoutSeconds else { throw WriterError.append("video input not ready after \(appendTimeoutSeconds)s") }
			usleep(1000)
			waited += min(max(Date().timeIntervalSince(checked), 0), longestCountedWaitSeconds)
			checked = Date()
		}
	}

	private func pixelBuffer(frame: UnsafePointer<UInt8>) throws -> CVPixelBuffer {
		guard let pool = adaptor.pixelBufferPool else { throw WriterError.append("no pixel buffer pool") }
		var buffer: CVPixelBuffer?
		guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess, let buffer else {
			throw WriterError.append("pixel buffer allocation failed")
		}
		CVPixelBufferLockBaseAddress(buffer, [])
		defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
		if pixelFormat == .rgb8 {
			copyRGB(frame, to: buffer)
		} else {
			copyBiPlanar(frame, to: buffer)
		}
		return buffer
	}

	private func copyRGB(_ rgb: UnsafePointer<UInt8>, to buffer: CVPixelBuffer) {
		let bgra = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
		let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
		for y in 0..<height {
			let src = rgb + y * width * 3
			let dst = bgra + y * bytesPerRow
			for x in 0..<width {
				dst[x * 4 + 0] = src[x * 3 + 2]
				dst[x * 4 + 1] = src[x * 3 + 1]
				dst[x * 4 + 2] = src[x * 3 + 0]
				dst[x * 4 + 3] = 255
			}
		}
	}

	private func copyBiPlanar(_ yuv: UnsafePointer<UInt8>, to buffer: CVPixelBuffer) {
		precondition(CVPixelBufferGetPlaneCount(buffer) == 2)
		let rowBytes = width * (pixelFormat == .p010 ? 2 : 1)
		var src = yuv
		for (plane, rows) in [height, height / 2].enumerated() {
			let dst = CVPixelBufferGetBaseAddressOfPlane(buffer, plane)!
			let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
			precondition(bytesPerRow >= rowBytes && CVPixelBufferGetHeightOfPlane(buffer, plane) >= rows)
			for y in 0..<rows {
				memcpy(dst + y * bytesPerRow, src, rowBytes)
				src += rowBytes
			}
		}
	}
}

enum InputPixelFormat: Int32 {
	case rgb8 = 0
	case nv12 = 1
	case p010 = 2

	func coreVideoType(fullRange: Bool) -> OSType {
		switch self {
		case .rgb8: kCVPixelFormatType_32BGRA
		case .nv12: fullRange ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
		case .p010: fullRange ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
		}
	}
}

let unspecifiedColorCode: Int32 = 2

struct ColorTags {
	let primaries: Int32
	let transfer: Int32
	let matrix: Int32
	let fullRange: Bool

	func compressionProperties() throws -> [CFString: Any] {
		var properties: [CFString: Any] = [:]
		for (key, code, name) in [
			(kVTCompressionPropertyKey_ColorPrimaries, primaries, CVColorPrimariesGetStringForIntegerCodePoint(primaries)),
			(kVTCompressionPropertyKey_TransferFunction, transfer, CVTransferFunctionGetStringForIntegerCodePoint(transfer)),
			(kVTCompressionPropertyKey_YCbCrMatrix, matrix, CVYCbCrMatrixGetStringForIntegerCodePoint(matrix)),
		] where code != unspecifiedColorCode {
			guard let name else { throw WriterError.setup("unknown \(key) code \(code)") }
			properties[key] = name.takeUnretainedValue()
		}
		return properties
	}
}

enum Projection: Int32 {
	case rectilinear = 0
	case halfEquirectangular = 1
	case equirectangular = 2
	case fisheye = 3

	@available(macOS 15.0, *)
	var coreMediaKind: CFString {
		switch self {
		case .rectilinear: kCMFormatDescriptionProjectionKind_Rectilinear
		case .halfEquirectangular: kCMFormatDescriptionProjectionKind_HalfEquirectangular
		case .equirectangular: kCMFormatDescriptionProjectionKind_Equirectangular
		case .fisheye: "Fisheye" as CFString
		}
	}
}

struct SpatialMetadata {
	let baselineMicrometers: UInt32
	let horizontalFOVMillidegrees: UInt32
	let disparityAdjustment: Int32

	@available(macOS 14.0, *)
	func compressionProperties(projection: Projection) throws -> [CFString: Any] {
		var properties: [CFString: Any] = [
			kVTCompressionPropertyKey_MVHEVCVideoLayerIDs: [0, 1],
			kVTCompressionPropertyKey_MVHEVCViewIDs: [0, 1],
			kVTCompressionPropertyKey_MVHEVCLeftAndRightViewIDs: [0, 1],
			kVTCompressionPropertyKey_HasLeftStereoEyeView: true,
			kVTCompressionPropertyKey_HasRightStereoEyeView: true,
			kVTCompressionPropertyKey_HeroEye: kCMFormatDescriptionHeroEye_Left,
			kVTCompressionPropertyKey_HorizontalDisparityAdjustment: disparityAdjustment,
			kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: 2.0,
		]
		if baselineMicrometers > 0 {
			properties[kVTCompressionPropertyKey_StereoCameraBaseline] = baselineMicrometers
		}
		if #available(macOS 14.4, *), horizontalFOVMillidegrees > 0 {
			properties[kVTCompressionPropertyKey_HorizontalFieldOfView] = horizontalFOVMillidegrees
		}
		if #available(macOS 15.0, *) {
			properties[kVTCompressionPropertyKey_ProjectionKind] = projection.coreMediaKind
		} else if projection != .rectilinear {
			throw WriterError.setup("\(projection) projection needs macOS 15 or later")
		}
		return properties
	}
}

@available(macOS 14.0, *)
final class AudioPassthrough {
	let reader: AVAssetReader
	let output: AVAssetReaderTrackOutput
	let input: AVAssetWriterInput
	let queue = DispatchQueue(label: "spatial-maker.audio")
	let done = DispatchGroup()
	var pending: CMSampleBuffer?

	init(sourceURL: URL, writer: AVAssetWriter) throws {
		let asset = AVURLAsset(url: sourceURL)
		let tracks = try loadAudioTracks(asset)
		guard let track = tracks.first else { throw WriterError.setup("no audio track in \(sourceURL.path)") }
		reader = try AVAssetReader(asset: asset)
		output = AVAssetReaderTrackOutput(track: track, outputSettings: [
			AVFormatIDKey: kAudioFormatLinearPCM,
			AVLinearPCMBitDepthKey: 16,
			AVLinearPCMIsFloatKey: false,
			AVLinearPCMIsBigEndianKey: false,
			AVLinearPCMIsNonInterleaved: false,
			AVSampleRateKey: 48000,
			AVNumberOfChannelsKey: 2,
		])
		guard reader.canAdd(output) else { throw WriterError.setup("cannot read audio track") }
		reader.add(output)
		if let audible = track.segments.first(where: { !$0.isEmpty }) {
			reader.timeRange = CMTimeRange(start: audible.timeMapping.target.start, duration: .positiveInfinity)
		}
		input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
			AVFormatIDKey: kAudioFormatMPEG4AAC,
			AVSampleRateKey: 48000,
			AVNumberOfChannelsKey: 2,
			AVEncoderBitRateKey: 192_000,
		])
		input.expectsMediaDataInRealTime = false
		guard writer.canAdd(input) else { throw WriterError.setup("cannot add audio input") }
		writer.add(input)
	}

	func read() -> CMTime? {
		guard reader.startReading() else { return nil }
		pending = output.copyNextSampleBuffer()
		return pending.map(CMSampleBufferGetOutputPresentationTimeStamp)
	}

	func feed() {
		guard pending != nil else {
			input.markAsFinished()
			return
		}
		done.enter()
		input.requestMediaDataWhenReady(on: queue) { [self] in
			while input.isReadyForMoreMediaData {
				guard let sample = pending, input.append(sample) else {
					input.markAsFinished()
					reader.cancelReading()
					done.leave()
					return
				}
				pending = output.copyNextSampleBuffer()
			}
		}
	}

	func waitUntilDone() {
		done.wait()
	}

	func cancel() {
		queue.sync { reader.cancelReading() }
		done.wait()
	}
}

@available(macOS 14.0, *)
func loadAudioTracks(_ asset: AVURLAsset) throws -> [AVAssetTrack] {
	let loaded = DispatchSemaphore(value: 0)
	var tracks: [AVAssetTrack]?
	var loadError: Error?
	asset.loadTracks(withMediaType: .audio) { loadedTracks, error in
		tracks = loadedTracks
		loadError = error
		loaded.signal()
	}
	loaded.wait()
	if let loadError { throw loadError }
	return tracks ?? []
}

enum WriterError: Error {
	case setup(String)
	case append(String)
	case finish(String)
}

// MARK: - C API for Rust FFI

private func writeError(
	_ message: String,
	into buffer: UnsafeMutablePointer<CChar>,
	capacity: Int
) {
	guard capacity > 0 else { return }
	message.withCString { source in
		let count = min(strlen(source), capacity - 1)
		buffer.assign(from: source, count: count)
		buffer[count] = 0
	}
}

@_cdecl("spatial_writer_create")
public func spatialWriterCreate(
	_ outputPathPtr: UnsafePointer<CChar>,
	_ audioSourcePathPtr: UnsafePointer<CChar>?,
	_ width: Int32,
	_ height: Int32,
	_ pixelFormatCode: Int32,
	_ projectionCode: Int32,
	_ colorPrimaries: Int32,
	_ colorTransfer: Int32,
	_ colorMatrix: Int32,
	_ colorFullRange: Bool,
	_ bitRate: Int64,
	_ baselineMicrometers: UInt32,
	_ horizontalFOVMillidegrees: UInt32,
	_ disparityAdjustment: Int32,
	_ errorBuffer: UnsafeMutablePointer<CChar>,
	_ errorCapacity: Int
) -> UnsafeMutableRawPointer? {
	guard #available(macOS 14.0, *) else {
		writeError("MV-HEVC encoding needs macOS 14 or later", into: errorBuffer, capacity: errorCapacity)
		return nil
	}
	guard let pixelFormat = InputPixelFormat(rawValue: pixelFormatCode) else {
		writeError("unknown pixel format \(pixelFormatCode)", into: errorBuffer, capacity: errorCapacity)
		return nil
	}
	guard let projection = Projection(rawValue: projectionCode) else {
		writeError("unknown projection \(projectionCode)", into: errorBuffer, capacity: errorCapacity)
		return nil
	}
	guard VTIsStereoMVHEVCEncodeSupported() else {
		writeError("this Mac cannot encode MV-HEVC", into: errorBuffer, capacity: errorCapacity)
		return nil
	}
	let outputURL = URL(fileURLWithPath: String(cString: outputPathPtr))
	let audioURL = audioSourcePathPtr.map { URL(fileURLWithPath: String(cString: $0)) }
	let spatial = SpatialMetadata(
		baselineMicrometers: baselineMicrometers,
		horizontalFOVMillidegrees: horizontalFOVMillidegrees,
		disparityAdjustment: disparityAdjustment
	)
	return autoreleasepool {
		do {
			let writer = try SpatialVideoWriter(
				outputURL: outputURL, audioSourceURL: audioURL,
				width: Int(width), height: Int(height),
				pixelFormat: pixelFormat, projection: projection,
				color: ColorTags(
					primaries: colorPrimaries, transfer: colorTransfer, matrix: colorMatrix, fullRange: colorFullRange
				),
				bitRate: bitRate,
				spatial: spatial
			)
			return Unmanaged.passRetained(writer).toOpaque()
		} catch {
			writeError("\(error)", into: errorBuffer, capacity: errorCapacity)
			return nil
		}
	}
}

@_cdecl("spatial_writer_append")
public func spatialWriterAppend(
	_ writerPtr: UnsafeMutableRawPointer,
	_ left: UnsafePointer<UInt8>,
	_ right: UnsafePointer<UInt8>,
	_ timeValue: Int64,
	_ timeScale: Int32,
	_ errorBuffer: UnsafeMutablePointer<CChar>,
	_ errorCapacity: Int
) -> Int32 {
	guard #available(macOS 14.0, *) else {
		writeError("MV-HEVC encoding needs macOS 14 or later", into: errorBuffer, capacity: errorCapacity)
		return -1
	}
	let writer = Unmanaged<SpatialVideoWriter>.fromOpaque(writerPtr).takeUnretainedValue()
	return autoreleasepool {
		do {
			try writer.append(left: left, right: right, time: CMTime(value: timeValue, timescale: timeScale))
			return 0
		} catch {
			writeError("\(error)", into: errorBuffer, capacity: errorCapacity)
			return -2
		}
	}
}

@_cdecl("spatial_writer_start_no_later_than")
public func spatialWriterStartNoLaterThan(_ writerPtr: UnsafeMutableRawPointer, _ ticks: Int64) {
	guard #available(macOS 14.0, *) else { return }
	let writer = Unmanaged<SpatialVideoWriter>.fromOpaque(writerPtr).takeUnretainedValue()
	writer.latestStart = CMTime(value: ticks, timescale: movieTimeScale)
}

@_cdecl("spatial_writer_cancel")
public func spatialWriterCancel(_ writerPtr: UnsafeMutableRawPointer) {
	guard #available(macOS 14.0, *) else { return }
	let writer = Unmanaged<SpatialVideoWriter>.fromOpaque(writerPtr).takeRetainedValue()
	autoreleasepool { writer.cancel() }
}

@_cdecl("spatial_writer_finish")
public func spatialWriterFinish(
	_ writerPtr: UnsafeMutableRawPointer,
	_ errorBuffer: UnsafeMutablePointer<CChar>,
	_ errorCapacity: Int
) -> Int32 {
	guard #available(macOS 14.0, *) else {
		writeError("MV-HEVC encoding needs macOS 14 or later", into: errorBuffer, capacity: errorCapacity)
		return -1
	}
	let writer = Unmanaged<SpatialVideoWriter>.fromOpaque(writerPtr).takeRetainedValue()
	return autoreleasepool {
		do {
			try writer.finish()
			return 0
		} catch {
			writeError("\(error)", into: errorBuffer, capacity: errorCapacity)
			return -2
		}
	}
}
