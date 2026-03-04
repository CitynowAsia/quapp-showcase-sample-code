import io
import os
import tempfile
import time
import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
import requests
from PIL import Image as PILImage
from pennylane import math as qml_math

TAU = 1e-3
OPTIMIZER_STEP_SIZE = 0.1
JPEG2000 = 'jpeg2000'
JPEG = 'jpeg'
S3_IMAGE_URL = 's3ImageUrl'
QUANTUM = 'quantum'
QUALITY = 'quality'
CLASSICAL_IMAGE_COMPRESSION = 'compression'
CLASSICAL_ALGORITHM = 'classicalAlgorithm'
COMPRESSED_IMAGE = 'compressedImage'
DECOMPRESSED_IMAGE = 'decompressedImage'
DIFFERENCE_IMAGE = 'differenceImage'
DIFFERENCE_STATS = 'differenceStats'
METRICS = 'metrics'
COMPRESSION_TIME = 'compressionTime'
COMPRESSED_IMAGE_SIZE = 'compressedImageSize'
COMPRESSION_TYPE = 'compressionType'
COMPRESSION_RATIO = 'compressionRatio'
MSE = 'mse'
MAE = 'mae'
NRMSE = 'nrmse'
PSNR = 'psnr'
RMSE = 'rmse'
SSIM = 'ssim'
BLOCK_SIZE = 'blockSize'
MAX_DIFF = 'maxDiff'
STD_DIFF = 'stdDiff'
MEAN_DIFF = 'meanDiff'
NUM_STEPS = 'numSteps'
PARAMETER_COUNT = 'parameterCount'
TRANSFER_PERCENTAGE = 'transferPercentage'
COSTS = 'costs'
GLOBAL_RESULTS = None

class CompressionProcessor:
    def __init__(self):
        self.compression_method = None
        self.quantum_processor = None
        self.compression_quality = None
        self.compression_ratio = None
        self.classical_results = None
    def process_image(self, image_url, algorithm, quality=None, compression=None):
        self.compression_method = algorithm
        start_time = time.time()
        if algorithm in [JPEG, JPEG2000]:
            result = self._process_classical(image_url, algorithm, quality, compression)
            end_time = time.time()
            if self.classical_results:
                self.classical_results[COMPRESSION_TIME] = end_time - start_time
            return result
        elif algorithm == QUANTUM:
            result = self._process_quantum(image_url, compression)
            end_time = time.time()
            if self.quantum_processor.results:
                self.quantum_processor.results[COMPRESSION_TIME] = end_time - start_time
            return result
        else:
            raise ValueError("Unsupported algorithm")
    def _process_classical(self, image_url, algorithm, quality, compression):
        global original_img, compressed_img
        response = requests.get(image_url)
        response.raise_for_status()
        filename = os.path.join('function', 'downloaded_image.jpg')
        os.makedirs('function', exist_ok=True)
        with open(filename, 'wb') as f:
            f.write(response.content)
        original_img = PILImage.open(filename)
        if original_img.mode != 'RGB':
            original_img = original_img.convert('RGB')
        if algorithm == JPEG:
            compressed_img = self._compress_jpeg(original_img, quality)
        else:
            try:
                compressed_img = self._compress_jpeg2000(original_img, compression)
            except Exception:
                return None
        self.classical_results = self._process_results()
        return self._create_simple_circuit()
    def _process_results(self):
        global original_img, compressed_img
        diff_image = self._calculate_difference_image(original_img, compressed_img)
        metrics = self._calculate_compression_metrics(original_img, compressed_img)
        return {
            COMPRESSED_IMAGE: np.array(compressed_img),
            DECOMPRESSED_IMAGE: np.array(compressed_img),
            COMPRESSED_IMAGE_SIZE: self.get_image_size_bytes(compressed_img),
            DIFFERENCE_IMAGE: diff_image,
            COMPRESSION_TYPE: 'lossy',
            METRICS: metrics
        }
    def get_image_size_bytes(self, image, format='JPEG', quality=90):
        buffer = io.BytesIO()
        image.save(buffer, format=format, quality=quality)
        return len(buffer.getvalue())
    def _process_quantum(self, image_url, compression_ratio):
        self.quantum_processor = QuantumImageProcessor()
        return self.quantum_processor.process_image(image_url, compression_ratio)
    def _create_simple_circuit(self):
        def simple_circuit():
            qml.Hadamard(wires=0)
            return qml.probs(wires=0), qml.probs()
        return simple_circuit
    def _compress_jpeg(self, image, quality=90):
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        result = PILImage.open(buffer)
        if result.mode != 'RGB':
            result = result.convert('RGB')
        return result
    def _compress_jpeg2000(self, image, compression=1000):
        try:
            buffer = io.BytesIO()
            q = max(1, min(100, int(compression / 10)))
            if 'JPEG2000' not in PILImage.core.supported_formats:
                image.save(buffer, format='JPEG', quality=95, optimize=True)
            else:
                image.save(buffer, format='JPEG2000', quality=q)
            buffer.seek(0)
            result = PILImage.open(buffer)
            if result.mode != 'RGB':
                result = result.convert('RGB')
            return result
        except Exception:
            return image
    def _calculate_difference_image(self, original, compressed):
        o = np.array(original)
        c = np.array(compressed)
        if len(o.shape) == 2 and len(c.shape) == 3:
            o = np.stack([o] * 3, axis=-1)
        elif len(o.shape) == 3 and len(c.shape) == 2:
            c = np.stack([c] * 3, axis=-1)
        elif len(o.shape) == 3 and o.shape[-1] == 4:
            o = o[..., :3]
        elif len(c.shape) == 3 and c.shape[-1] == 4:
            c = c[..., :3]
        diff = o.astype(np.int16) - c.astype(np.int16)
        return np.clip(diff + 128, 0, 255).astype(np.uint8)
    def _calculate_ssim(self, o, c):
        from skimage.metrics import structural_similarity as ssim
        if isinstance(o, PILImage.Image): o = np.array(o)
        if isinstance(c, PILImage.Image): c = np.array(c)
        min_size = min(o.shape)
        win = min(7, min_size)
        if win % 2 == 0: win -= 1
        win = max(3, win)
        return ssim(o, c, data_range=1.0, multichannel=False, win_size=win)
    def _calculate_compression_metrics(self, original, compressed):
        o = np.array(original).astype(float)
        c = np.array(compressed).astype(float)
        mse = np.mean((o - c) ** 2)
        psnr = float('inf') if mse == 0 else 20 * np.log10(255.0 / np.sqrt(mse))
        mae = np.mean(np.abs(o - c))
        rmse = np.sqrt(mse)
        nrmse = rmse / (np.max(o) - np.min(o))
        ssim = self._calculate_ssim(o, c)
        orig_size = os.path.getsize('function/downloaded_image.jpg')
        tmp = 'function/compressed_temp.jpg'
        compressed.save(tmp, quality=95)
        comp_size = os.path.getsize(tmp)
        os.remove(tmp)
        ratio = orig_size / comp_size
        return {MSE: float(mse), PSNR: float(psnr), SSIM: float(ssim), MAE: float(mae), RMSE: float(rmse), NRMSE: float(nrmse), COMPRESSION_RATIO: float(ratio)}
class QuantumImageProcessor:
    def __init__(self):
        self.num_qubits = None
        self.num_layers = None
        self.compression_ratio = None
        self.image_obj = None
        self.optimized_thetas = None
        self.block_size = None
        self.results = {NUM_STEPS: [], COSTS: [], TRANSFER_PERCENTAGE: 0}

    def process_image(self, image_url, compression_ratio, image_size=8):
        self.compression_ratio = compression_ratio
        self.block_size = compression_ratio
        original_img = self._load_and_prepare_image(image_url, image_size)
        self.num_qubits = int(np.ceil(np.log2(compression_ratio ** 2)))
        self.num_layers = self.num_qubits
        self.image_obj = QuantumImage(original_img, compression_ratio)
        self.image_obj.optimize_all_blocks(num_layers=self.num_layers)
        self._collect_results()
        self.optimized_thetas = self._get_optimized_parameters()
        reconstructed_img = self.decompress_image()
        self.results[METRICS] = self.calculate_metrics(original_img, reconstructed_img)
        self.results[DECOMPRESSED_IMAGE] = reconstructed_img
        diff_image, diff_stats = self.calculate_quantum_difference_image(
            self.image_obj.img_array, reconstructed_img
        )
        self.results[DIFFERENCE_IMAGE] = diff_image
        self.results[DIFFERENCE_STATS] = diff_stats
        self.results[COMPRESSED_IMAGE_SIZE] = len(self.optimized_thetas) * 4
        global GLOBAL_RESULTS
        GLOBAL_RESULTS = self.results
        return self._create_parameterized_circuit()

    @staticmethod
    def _load_and_prepare_image(image_url, target_size):
        response = requests.get(image_url)
        response.raise_for_status()
        img_data = io.BytesIO(response.content)
        img = PILImage.open(img_data).convert('L')
        img = img.resize((target_size, target_size), PILImage.Resampling.LANCZOS)
        return np.array(img)

    def _create_parameterized_circuit(self):
        dev = qml.device("default.qubit", wires=self.num_qubits)

        @qml.qnode(dev)
        def circuit():
            k = 0
            for _ in range(self.num_layers):
                for i in range(self.num_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.num_qubits - 1, 0])
                for i in range(self.num_qubits):
                    qml.RX(self.optimized_thetas[k], wires=i)
                    qml.RY(self.optimized_thetas[k + 1], wires=i)
                    qml.RZ(self.optimized_thetas[k + 2], wires=i)
                    k += 3
            return qml.state()

        return circuit

    def _get_optimized_parameters(self):
        params = []
        for row in self.image_obj.blocks:
            for block in row:
                if block.thetas is not None:
                    params.extend(block.thetas)
        return pnp.array(params)

    def calculate_quantum_difference_image(self, original, reconstructed):
        if isinstance(original, PILImage.Image): 
            original = np.array(original)
        if isinstance(reconstructed, PILImage.Image): 
            reconstructed = np.array(reconstructed)
        original = original.astype(np.float32) / 255.0
        reconstructed = reconstructed.astype(np.float32) / 255.0
        diff = original - reconstructed
        diff_rgb = np.zeros((*original.shape, 3), dtype=np.float32)
        diff_rgb[..., 0] = np.clip(diff * (diff > 0), 0, 1)
        diff_rgb[..., 2] = np.clip(-diff * (diff < 0), 0, 1)

        if self.block_size > 1:
            diff_rgb[::self.block_size, :, 1] = 0.5
            diff_rgb[:, ::self.block_size, 1] = 0.5

        abs_diff = np.abs(diff)
        if np.max(abs_diff) > 0:
            diff_rgb *= 2.0
            diff_rgb = np.clip(diff_rgb, 0, 1)

        intensity = np.sqrt(np.sum(diff_rgb ** 2, axis=-1))
        max_intensity = np.max(intensity)

        if max_intensity > 0:
            scale = intensity / max_intensity
            for c in range(3):
                diff_rgb[..., c] *= (0.3 + 0.7 * scale)

        diff_rgb = (diff_rgb * 255).astype(np.uint8)
        stats = {
            MAX_DIFF: float(np.max(abs_diff)),
            MEAN_DIFF: float(np.mean(abs_diff)),
            STD_DIFF: float(np.std(diff)),
            BLOCK_SIZE: self.block_size
        }
        return diff_rgb, stats

    def _collect_results(self):
        self.results[NUM_STEPS] = self.image_obj.get_min_steps()
        self.results[COSTS] = self.image_obj.get_costs()
        self.results[TRANSFER_PERCENTAGE] = self.image_obj.get_transfer_percentage()
        self.results[COMPRESSED_IMAGE] = self.image_obj.get_compressed_image()
        self.results[PARAMETER_COUNT] = len(self._get_optimized_parameters())

    def decompress_image(self):
        if self.optimized_thetas is None or len(self.optimized_thetas) == 0:
            raise ValueError("Image must be processed first")
        compressed_img = self.image_obj.img_array
        h, w = compressed_img.shape
        reconstructed = np.zeros((h, w))
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                block = self.image_obj.blocks[i // self.block_size][j // self.block_size]
                rec_block = self._reconstruct_block(block)
                bh = min(self.block_size, h - i)
                bw = min(self.block_size, w - j)
                rec_block = rec_block[:bh * bw].reshape((bh, bw))
                reconstructed[i:i + bh, j:j + bw] = rec_block
        return reconstructed

    def _reconstruct_block(self, block):
        num_qubits = int(np.ceil(np.log2(self.compression_ratio ** 2)))
        dev = qml.device("default.qubit", wires=num_qubits)

        @qml.qnode(dev)
        def circuit():
            k = 0
            for _ in range(self.num_layers):
                for i in range(num_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[num_qubits - 1, 0])
                for i in range(num_qubits):
                    qml.RX(block.thetas[k], wires=i)
                    qml.RY(block.thetas[k + 1], wires=i)
                    qml.RZ(block.thetas[k + 2], wires=i)
                    k += 3
            return qml.probs(wires=range(num_qubits))

        probs = circuit()
        max_val = np.max(block.block_data)
        reconstructed = probs * max_val * len(probs)
        return reconstructed[:len(block.block_data)]
    def calculate_metrics(self, original_img, reconstructed_img):
        if original_img.shape != reconstructed_img.shape:
            reconstructed_img = self._resize_to_match(original_img, reconstructed_img)

        o = original_img / 255.0
        r = reconstructed_img / 255.0

        mse = np.mean((o - r) ** 2)
        psnr = float('inf') if mse == 0 else 10 * np.log10(1.0 / mse)

        from skimage.metrics import structural_similarity as ssim
        s = ssim(o, r, data_range=1.0, multichannel=False)

        mae = np.mean(np.abs(o - r))
        rmse = np.sqrt(mse)
        denom = np.max(o) - np.min(o)
        nrmse = rmse / denom if denom != 0 else 0

        ratio = self._calculate_compression_ratio(original_img)

        return {
            MSE: float(mse),
            PSNR: float(psnr),
            SSIM: float(s),
            MAE: float(mae),
            RMSE: float(rmse),
            NRMSE: float(nrmse),
            COMPRESSION_RATIO: float(ratio)
        }

    def _calculate_compression_ratio(self, original_img):
        orig_size = original_img.size
        num_params = len(self.optimized_thetas)
        comp_size = num_params * 4
        return orig_size / comp_size

    @staticmethod
    def _resize_to_match(target, img):
        from PIL import Image
        img_pil = Image.fromarray(img)
        return np.array(
            img_pil.resize(target.shape[::-1], Image.Resampling.LANCZOS)
        )


class QuantumImage:
    def __init__(self, img_array, block_size):
        self.img_array = img_array
        self.block_size = block_size
        self.blocks = self._create_quantum_blocks()

    def _create_quantum_blocks(self):
        h, w = self.img_array.shape
        pad_h = (self.block_size - h % self.block_size) % self.block_size
        pad_w = (self.block_size - w % self.block_size) % self.block_size

        padded_img = np.pad(self.img_array, ((0, pad_h), (0, pad_w)), mode="constant")

        blocks = []
        for i in range(0, padded_img.shape[0], self.block_size):
            row = []
            for j in range(0, padded_img.shape[1], self.block_size):
                block = padded_img[i:i + self.block_size, j:j + self.block_size]
                row.append(QuantumBlock(block.flatten(), i, j))
            blocks.append(row)

        return blocks

    def optimize_all_blocks(self, num_layers):
        for i in range(len(self.blocks)):
            for j in range(len(self.blocks[0])):
                self.blocks[i][j].optimize(num_layers)

    def get_min_steps(self):
        return [block.min_steps for row in self.blocks for block in row]

    def get_costs(self):
        return [block.cost for row in self.blocks for block in row]

    def get_transfer_percentage(self):
        total = len(self.blocks) * len(self.blocks[0])
        transferred = sum(block.is_transferred for row in self.blocks for block in row)
        return transferred / total

    def get_compressed_image(self):
        return self.img_array


class QuantumBlock:
    def __init__(self, block_data, i, j):
        self.block_data = block_data
        self.i = i
        self.j = j
        self.thetas = None
        self.cost = np.inf
        self.is_transferred = False
        self.min_steps = 0

    def optimize(self, num_layers, max_steps=100):
        state = self._prepare_quantum_state()
        num_qubits = int(np.ceil(np.log2(len(state))))

        dev = qml.device("default.qubit", wires=num_qubits)

        @qml.qnode(dev)
        def circuit(thetas):
            self._apply_layered_circuit(thetas, num_layers, num_qubits)
            return qml.state()

        thetas = pnp.random.uniform(0, 2 * np.pi, size=3 * num_layers * num_qubits)
        opt = qml.AdamOptimizer(OPTIMIZER_STEP_SIZE)

        for step in range(max_steps):
            thetas, cost = opt.step_and_cost(
                lambda params: self._cost_function(params, circuit, state), thetas
            )
            if cost < TAU:
                self.is_transferred = True
                break

        self.thetas = thetas
        self.cost = cost
        self.min_steps = step + 1

    @staticmethod
    def _apply_layered_circuit(thetas, num_layers, num_qubits):
        k = 0
        for _ in range(num_layers):
            for i in range(num_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[num_qubits - 1, 0])

            for i in range(num_qubits):
                qml.RX(thetas[k], wires=i)
                qml.RY(thetas[k + 1], wires=i)
                qml.RZ(thetas[k + 2], wires=i)
                k += 3

    @staticmethod
    def _cost_function(params, circuit, target_state):
        circuit_state = circuit(params)
        if hasattr(circuit_state, "numpy"):
            circuit_state = circuit_state.numpy()
        overlap = qml_math.sum(qml_math.conj(target_state) * circuit_state)
        fidelity = qml_math.abs(overlap) ** 2
        return 1 - fidelity

    def _prepare_quantum_state(self):
        state = self.block_data.astype(np.float64)
        norm = np.linalg.norm(state)
        if norm > 0:
            state = state / norm
        target_size = 2 ** int(np.ceil(np.log2(len(state))))
        if len(state) < target_size:
            state = np.pad(state, (0, target_size - len(state)))
        return state
        
def processing(invocation_input):
    global GLOBAL_RESULTS

    image_url = invocation_input.get(S3_IMAGE_URL)
    quality = invocation_input.get(QUALITY, 90)
    compression = invocation_input.get(CLASSICAL_IMAGE_COMPRESSION, 1000)
    classical_algorithm = invocation_input.get(CLASSICAL_ALGORITHM, JPEG)
    block_size = invocation_input.get(BLOCK_SIZE, 2)

    classical_processor = CompressionProcessor()

    if classical_algorithm == JPEG:
        classical_processor.process_image(image_url, JPEG, quality, None)
    else:
        classical_processor.process_image(image_url, JPEG2000, None, compression)

    classical_results = classical_processor.classical_results

    quantum_circuit = classical_processor.process_image(
        image_url, QUANTUM, None, block_size
    )

    quantum_results = classical_processor.quantum_processor.results

    GLOBAL_RESULTS = [classical_results, quantum_results]

    return quantum_circuit



def post_processing(job_result):
    return GLOBAL_RESULTS

