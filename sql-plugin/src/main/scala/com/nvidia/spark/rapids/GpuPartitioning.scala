/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ContiguousTable, Cuda, DeviceMemoryBuffer, HostMemoryBuffer, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.jni.kudo.KudoGpuSerializer

import org.apache.spark.TaskContext
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.vectorized.ColumnarBatch

trait GpuPartitioning extends Partitioning {
  private[this] val (
    maxCpuBatchSize, maxCompressionBatchSize, _useGPUShuffle,
        _useKudoGPUSlicing, _useMultiThreadedShuffle) = {
    val rapidsConf = new RapidsConf(SQLConf.get)
    (rapidsConf.shuffleParitioningMaxCpuBatchSize,
      rapidsConf.shuffleCompressionMaxBatchMemory,
      GpuShuffleEnv.useGPUShuffle(rapidsConf),
      rapidsConf.shuffleKudoGpuSerializerEnabled,
      GpuShuffleEnv.useMultiThreadedShuffle(rapidsConf))
  }

  // Lift once GPU shuffle supports long (64-bit) serialized-slice offsets.
  // protected[rapids] so tests can override it to exercise the guard below.
  protected[rapids] def maxGpuSerializedSliceBytes: Long = Int.MaxValue

  final def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    throw new IllegalStateException(
      "Partitioners do not support columnarEval, only columnarEvalAny")
  }

  def usesGPUShuffle: Boolean = _useGPUShuffle

  def usesKudoGPUSlicing: Boolean = _useKudoGPUSlicing

  def usesMultiThreadedShuffle: Boolean = _useMultiThreadedShuffle

  def sliceBatch(vectors: Array[RapidsHostColumnVector], start: Int, end: Int): ColumnarBatch = {
    var ret: ColumnarBatch = null
    val count = end - start
    if (count > 0) {
      ret = new ColumnarBatch(vectors.map(vec => new SlicedGpuColumnVector(vec, start, end)))
      ret.setNumRows(count)
    }
    ret
  }

  def sliceInternalOnGpuAndClose(numRows: Int, partitionIndexes: Array[Int],
      partitionColumns: Array[GpuColumnVector]): Array[ColumnarBatch] = {
    // The first index will always be 0, so we need to skip it.
    val batches = if (numRows > 0) {
      val parts = partitionIndexes.slice(1, partitionIndexes.length)
      closeOnExcept(new ArrayBuffer[ColumnarBatch](numPartitions)) { splits =>
        // LSHF over UCX: when lenc.shuffleEnabled=true and no other shuffle codec is forced,
        // encode directly from partitionColumns via LencNative.splitAndEncodeShuffleToDevice
        // (SKIPPING uncompressed contiguousSplit completely!) and wrap as GpuCompressedColumnVector
        // with CodecType.LSHF so UCX cuda_ipc / RDMA & SpillFramework carry compressed GPU buffers!
        val useLshfUcx = GpuShuffleEnv.rapidsShuffleCodec.isEmpty &&
          org.apache.spark.sql.internal.SQLConf.get
            .getConfString("spark.rapids.sql.lenc.shuffleEnabled", "false").toBoolean &&
          partitionColumns.forall { col =>
            !col.getBase.getType.isNestedType
          }
        if (useLshfUcx) {
          val numCols = partitionColumns.length
          val kudoHdr = 28L + ((numCols + 7) / 8).toLong
          val totalInputBytes = GpuColumnVector.getTotalDeviceMemoryUsed(partitionColumns)
          val dmbs = withResource(partitionColumns) { _ =>
            withResource(new Table(partitionColumns.map(_.getBase).toArray: _*)) { table =>
              withRetryNoSplit {
                com.nvidia.spark.rapids.jni.LencNative.splitAndEncodeShuffleToDevice(table, parts: _*)
              }
            }
          }
          withResource(dmbs) { bufs =>
            val dData = bufs(0)
            val dOffs = bufs(1)
            val nParts = parts.length + 1
            val hOffs = new Array[Long](nParts + 1)
            withResource(HostMemoryBuffer.allocate(dOffs.getLength)) { hOffBuf =>
              hOffBuf.copyFromDeviceBuffer(dOffs)
              var i = 0
              while (i <= nParts) {
                hOffs(i) = hOffBuf.getLong(i.toLong * 8L)
                i += 1
              }
            }
            var p = 0
            while (p < nParts) {
              val rowStart = if (p == 0) 0 else parts(p - 1)
              val rowEnd = if (p + 1 < nParts) parts(p) else numRows
              val pRows = rowEnd - rowStart
              val pOff = hOffs(p)
              val pLen = hOffs(p + 1) - pOff
              // Strip the KudoTableHeader prefix (28 + ceil(ncols/8) bytes) so the UCX buffer
              // begins directly at LshfHeader ("LSHF" magic) with exact relative payload offsets!
              val lshfOff = pOff + kudoHdr
              val lshfLen = pLen - kudoHdr
              if (pRows > 0 && lshfLen > 0L) {
                val estUncomp = math.max(lshfLen, (totalInputBytes.toDouble * pRows / numRows).toLong)
                val meta = MetaUtils.buildLshfTableMeta(lshfLen, estUncomp, pRows.toLong)
                withResource(DeviceMemoryBuffer.allocate(lshfLen)) { partBuf =>
                  partBuf.copyFromDeviceBufferAsync(0L, dData, lshfOff, lshfLen, Cuda.DEFAULT_STREAM)
                  splits.append(GpuCompressedColumnVector.from(partBuf, meta))
                }
              } else {
                splits.append(null)
              }
              p += 1
            }
          }
        } else {
          val contiguousTables = withResource(partitionColumns) { _ =>
            withResource(new Table(partitionColumns.map(_.getBase).toArray: _*)) { table =>
              table.contiguousSplit(parts: _*)
            }
          }
          GpuShuffleEnv.rapidsShuffleCodec match {
            case Some(codec) =>
              compressSplits(splits, codec, contiguousTables)
            case None =>
              // GpuPackedTableColumn takes ownership of the contiguous tables
              closeOnExcept(contiguousTables) { cts =>
                cts.foreach { ct => splits.append(GpuPackedTableColumn.from(ct)) }
              }
          }
        }
        // synchronize our stream to ensure we have caught up with contiguous split / LSHF encode
        // as downstream consumers (RapidsShuffleManager) will add hundreds of buffers
        // to the spill framework, this makes it so here we synchronize once.
        Cuda.DEFAULT_STREAM.sync()
        splits.toArray
      }
    } else {
      Array[ColumnarBatch]()
    }

    GpuSemaphore.releaseIfNecessary(TaskContext.get())
    batches
  }

  private def reslice(batch: ColumnarBatch, numSlices: Int): Seq[ColumnarBatch] = {
    if (batch.numCols() > 0) {
      withResource(batch) { _ =>
        val totalRows = batch.numRows()
        val rowsPerBatch = math.ceil(totalRows.toDouble / numSlices).toInt
        val first = batch.column(0).asInstanceOf[SlicedGpuColumnVector]
        val startOffset = first.getStart
        val endOffset = first.getEnd
        val hostColumns = (0 until batch.numCols()).map { index =>
          batch.column(index).asInstanceOf[SlicedGpuColumnVector].getWrap
        }.toArray

        startOffset.until(endOffset, rowsPerBatch).map { startIndex =>
          val end = math.min(startIndex + rowsPerBatch, endOffset)
          sliceBatch(hostColumns, startIndex, end)
        }.toList
      }
    } else {
      // This should never happen, but...
      Seq(batch)
    }
  }

  def sliceInternalOnCpuAndClose(numRows: Int, partitionIndexes: Array[Int],
      partitionColumns: Array[GpuColumnVector]): Array[(ColumnarBatch, Int)] = {
    // We need to make sure that we have a null count calculated ahead of time.
    // This should be a temp work around.
    partitionColumns.foreach(_.getBase.getNullCount)
    val totalInputSize = GpuColumnVector.getTotalDeviceMemoryUsed(partitionColumns)
    val mightNeedToSplit = totalInputSize > maxCpuBatchSize

    // We have to wrap the NvtxWithMetrics over both copyToHostAsync and corresponding CudaSync,
    // because the copyToHostAsync calls above are not guaranteed to be asynchronous (e.g.: when
    // the copy is from pageable memory, and we're not guaranteed to be using pinned memory).
    val hostPartColumns = NvtxIdWithMetrics(NvtxRegistry.PARTITION_D2H, d2hCopyTime) {
      val hostColumns = withResource(partitionColumns) { _ =>
        withRetryNoSplit {
          partitionColumns.safeMap(_.copyToHostAsync(Cuda.DEFAULT_STREAM))
        }
      }
      closeOnExcept(hostColumns) { _ =>
        Cuda.DEFAULT_STREAM.sync()
      }
      hostColumns
    }

    withResource(hostPartColumns) { _ =>
      // Leaving the GPU for a while
      GpuSemaphore.releaseIfNecessary(TaskContext.get())

      val origParts = new Array[ColumnarBatch](numPartitions)
      var start = 0
      for (i <- 1 until Math.min(numPartitions, partitionIndexes.length)) {
        val idx = partitionIndexes(i)
        origParts(i - 1) = sliceBatch(hostPartColumns, start, idx)
        start = idx
      }
      origParts(numPartitions - 1) = sliceBatch(hostPartColumns, start, numRows)
      val tmp = origParts.zipWithIndex.filter(_._1 != null)
      // Spark CPU shuffle in some cases has limits on the size of the data a single
      //  row can have. It is a little complicated because the limit is on the compressed
      //  and encrypted buffer, but for now we are just going to assume it is about the same
      // size.
      if (mightNeedToSplit) {
        tmp.flatMap {
          case (batch, part) =>
            val totalSize = if (batch.numCols() > 0) {
              batch.column(0) match {
                case _: SlicedGpuColumnVector =>
                  SlicedGpuColumnVector.getTotalHostMemoryUsed(batch)
                case _: SlicedSerializedColumnVector =>
                  SlicedSerializedColumnVector.getTotalHostMemoryUsed(batch)
                case _ =>
                  0L
              }
            } else {
              0L
            }
            val numOutputBatches =
              math.ceil(totalSize.toDouble / maxCpuBatchSize).toInt
            if (numOutputBatches > 1) {
              // For now we are going to slice it on number of rows instead of looking
              // at each row to try and decide. If we get in trouble we can probably
              // make this recursive and keep splitting more until it is small enough.
              reslice(batch, numOutputBatches).map { subBatch =>
                (subBatch, part)
              }
            } else {
              Seq((batch, part))
            }
        }
      } else {
        tmp
      }
    }
  }

  private def isLencShuffleSupported(table: Table): Boolean = {
    val conf = org.apache.spark.sql.internal.SQLConf.get
    if (!conf.getConfString("spark.rapids.sql.lenc.shuffleEnabled", "false").toBoolean) {
      return false
    }
    // Skip multi-pass GPU compression on tiny shuffle batches where metadata + kernel launch
    // latency exceeds transferring the uncompressed payload via single-kernel KudoGpuSerializer.
    val minRows = conf.getConfString("spark.rapids.sql.lenc.shuffleMinRows", "4096").toLong
    val minBytes = conf.getConfString("spark.rapids.sql.lenc.shuffleMinBytes", "131072").toLong
    if (table.getRowCount < minRows) {
      return false
    }
    var i = 0
    val nc = table.getNumberOfColumns
    var totalDevBytes = 0L
    while (i < nc) {
      val cv = table.getColumn(i)
      if (cv.getType.isNestedType) {
        return false
      }
      totalDevBytes += cv.getDeviceMemorySize
      i += 1
    }
    totalDevBytes >= minBytes
  }

  private def gpuSplitAndSerialize(table: Table, slices: Int*): Array[DeviceMemoryBuffer] = {
    NvtxRegistry.GPU_KUDO_SERIALIZE {
      withRetryNoSplit {
        if (isLencShuffleSupported(table)) {
          com.nvidia.spark.rapids.jni.LencNative.splitAndEncodeShuffleToDevice(table, slices: _*)
        } else {
          KudoGpuSerializer.splitAndSerializeToDevice(table, slices: _*)
        }
      }
    }
  }

  private def sliceAndSerializeOnGpu(numRows: Int, partitionIndexes: Array[Int],
      partitionColumns: Array[GpuColumnVector]): Array[(ColumnarBatch, Int)] = {
    partitionColumns.foreach(_.getBase.getNullCount)
    val (dataHost, offsetsHost) = withResource(partitionColumns) { _ =>
      withResource(new Table(partitionColumns.map(_.getBase).toArray: _*)) { table =>
        withResource(gpuSplitAndSerialize(table,
          partitionIndexes.tail: _*)) { dmbs =>
          val data = dmbs(0)
          val offsets = dmbs(1)
          // This bound keeps the later Long->Int narrowings lossless:
          // offsetsHost.getLong(..).toInt and dataHost.getLength.toInt
          // (dataHost is sized to data.getLength).
          require(data.getLength <= maxGpuSerializedSliceBytes,
            s"GPU-serialized shuffle batch is ${data.getLength} bytes, exceeding the " +
            s"$maxGpuSerializedSliceBytes-byte (2GB) limit addressable by the Int " +
            s"serialized-slice offsets; reduce spark.rapids.sql.batchSizeBytes")
          NvtxIdWithMetrics(NvtxRegistry.PARTITION_D2H, d2hCopyTime) {
            closeOnExcept(HostMemoryBuffer.allocate(data.getLength)) { dataHost =>
              closeOnExcept(HostMemoryBuffer.allocate(offsets.getLength)) { offsetsHost =>
                NvtxRegistry.GPU_KUDO_COPY_TO_HOST {
                  dataHost.copyFromDeviceBufferAsync(data, Cuda.DEFAULT_STREAM)
                  offsetsHost.copyFromDeviceBufferAsync(offsets, Cuda.DEFAULT_STREAM)
                  Cuda.DEFAULT_STREAM.sync()
                }
                (dataHost, offsetsHost)
              }
            }
          }
        }
      }
    }
    GpuSemaphore.releaseIfNecessary(TaskContext.get())

    NvtxRegistry.GPU_KUDO_SLICE_BUFFERS {
      withResource(Seq(dataHost, offsetsHost)) { _ =>
        val numSlices = numPartitions + 1
        val elemSize = offsetsHost.getLength / numSlices

        val res = new Array[ColumnarBatch](numPartitions)
        var start = 0
        var prevIndex: Int = 0
        for (i <- 1 until numPartitions) {
          val idx = offsetsHost.getLong((i) * elemSize).toInt
          val partNumRows = partitionIndexes(i) - prevIndex
          if (partNumRows > 0) {
            res(i - 1) = new ColumnarBatch(Array(
              new SlicedSerializedColumnVector(dataHost, start, idx)))
            res(i - 1).setNumRows(partNumRows)
          }
          prevIndex = partitionIndexes(i)
          start = idx
        }
        val partNumRows = numRows - prevIndex
        if (partNumRows > 0) {
          res(numPartitions - 1) = new ColumnarBatch(Array(
            new SlicedSerializedColumnVector(dataHost, start, dataHost.getLength.toInt)))
          res(numPartitions - 1).setNumRows(partNumRows)
        }

        res.zipWithIndex.filter(_._1 != null)
      }
    }
  }

  def sliceInternalGpuOrCpuAndClose(numRows: Int, partitionIndexes: Array[Int],
      partitionColumns: Array[GpuColumnVector]): Array[(ColumnarBatch, Int)] = {
    // Item 2: When LencGpuShuffle is active on GPU slicing (Kudo OR UCX!), pass DICTIONARY32
    // straight into lenc_shuffle.cu (zero decode + zero re-encode!) unless an unsupported type forces fallback.
    val lencHandlesDict32 = (usesKudoGPUSlicing || (usesGPUShuffle && GpuShuffleEnv.rapidsShuffleCodec.isEmpty)) &&
      partitionColumns.nonEmpty &&
      org.apache.spark.sql.internal.SQLConf.get
        .getConfString("spark.rapids.sql.lenc.shuffleEnabled", "false").toBoolean &&
      partitionColumns.forall { col =>
        !col.getBase.getType.isNestedType
      }
    val decodedCols = if (!lencHandlesDict32 && partitionColumns.exists(
        _.getBase.getType == ai.rapids.cudf.DType.DICTIONARY32)) {
      withResource(partitionColumns) { cols =>
        cols.safeMap { col =>
          if (col.getBase.getType == ai.rapids.cudf.DType.DICTIONARY32) {
            GpuColumnVector.from(
              com.nvidia.spark.rapids.jni.LencNative.decodeDictionary(col.getBase),
              col.dataType())
          } else {
            col.incRefCount()
          }
        }
      }
    } else {
      partitionColumns
    }
    // Both GPU slicers build a cuDF Table, which cannot hold a rows-only batch. The CPU
    // slicer cuts one by row count, and every shuffle writer accepts its zero-column slices.
    val rowsOnly = decodedCols.isEmpty
    if (usesKudoGPUSlicing && !rowsOnly) {
      sliceAndSerializeOnGpu(numRows, partitionIndexes, decodedCols)
    } else {
      val sliceOnGpu = usesGPUShuffle && !rowsOnly
      val nvtxId = if (sliceOnGpu) {
        NvtxRegistry.SLICE_INTERNAL_GPU
      } else {
        NvtxRegistry.SLICE_INTERNAL_CPU
      }
      // If we are not using the Rapids shuffle we fall back to CPU splits way to avoid the hit
      // for large number of small splits.
      nvtxId {
        if (sliceOnGpu) {
          val tmp = sliceInternalOnGpuAndClose(numRows, partitionIndexes, decodedCols)
          tmp.zipWithIndex.filter(_._1 != null)
        } else {
          sliceInternalOnCpuAndClose(numRows, partitionIndexes, decodedCols)
        }
      }
    }
  }

  /**
   * Compress contiguous tables representing the splits into compressed columnar batches.
   * Contiguous tables corresponding to splits with no data will not be compressed.
   * @param outputBatches where to collect the corresponding columnar batches for the splits
   * @param codec compression codec to use
   * @param contiguousTables contiguous tables to compress
   */
  def compressSplits(
      outputBatches: ArrayBuffer[ColumnarBatch],
      codec: TableCompressionCodec,
      contiguousTables: Array[ContiguousTable]): Unit = {
    withResource(codec.createBatchCompressor(maxCompressionBatchSize,
        Cuda.DEFAULT_STREAM)) { compressor =>
      // tracks batches with no data and the corresponding output index for the batch
      val emptyBatches = new ArrayBuffer[(ColumnarBatch, Int)]

      // add each table either to the batch to be compressed or to the empty batch tracker
      contiguousTables.zipWithIndex.foreach { case (ct, i) =>
        if (ct.getRowCount == 0) {
          emptyBatches.append((GpuPackedTableColumn.from(ct), i))
        } else {
          compressor.addTableToCompress(ct)
        }
      }

      withResource(compressor.finish()) { compressedTables =>
        var compressedTableIndex = 0
        var outputIndex = 0
        emptyBatches.foreach { case (emptyBatch, emptyOutputIndex) =>
          require(emptyOutputIndex >= outputIndex)
          // add any compressed batches that need to appear before the next empty batch
          val numCompressedToAdd = emptyOutputIndex - outputIndex
          (0 until numCompressedToAdd).foreach { _ =>
            val compressedTable = compressedTables(compressedTableIndex)
            outputBatches.append(GpuCompressedColumnVector.from(compressedTable))
            compressedTableIndex += 1
          }
          outputBatches.append(emptyBatch)
          outputIndex = emptyOutputIndex + 1
        }

        // add any compressed batches that remain after the last empty batch
        (compressedTableIndex until compressedTables.length).foreach { i =>
          val ct = compressedTables(i)
          outputBatches.append(GpuCompressedColumnVector.from(ct))
        }
      }
    }
  }

  private var d2hCopyTime: GpuMetric = NoopMetric

  /**
   * Setup sub-metrics for the performance debugging of GpuPartition. This method is expected to
   * be called at the query planning stage. Therefore, this method is NOT thread safe.
   */
  def setupDebugMetrics(metrics: Map[String, GpuMetric]): Unit = {
    metrics.get(GpuMetric.COPY_TO_HOST_TIME).foreach(d2hCopyTime = _)
  }
}
