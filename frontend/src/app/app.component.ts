import { Component, ElementRef, ViewChild, AfterViewInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpClient } from '@angular/common/http';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './app.component.html',
  styleUrls: ['./app.component.css']
})
export class AppComponent implements AfterViewInit {
  @ViewChild('canvas') canvasRef!: ElementRef<HTMLCanvasElement>;

  private ctx!: CanvasRenderingContext2D;
  private isDrawing = false;

  // Model and UI state
  prediction: number | null = null;
  probabilities: number[] = [];
  isPending = false;
  errorMessage: string | null = null;
  apiLatency: number | null = null;

  // 28x28 thumbnail of the drawing
  thumbnailPixels: number[][] = Array(28).fill(0).map(() => Array(28).fill(0));
  hasDrawnSomething = false;

  constructor(private http: HttpClient) { }

  ngAfterViewInit() {
    const canvas = this.canvasRef.nativeElement;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) {
      this.errorMessage = "Failed to initialize the Canvas 2D context.";
      return;
    }
    this.ctx = context;
    this.clearCanvas();
  }

  // ── Mouse Drawing Event Handlers ──────────────────────────────────────────

  onMouseDown(e: MouseEvent) {
    this.startDrawing(e.offsetX, e.offsetY);
  }

  onMouseMove(e: MouseEvent) {
    if (!this.isDrawing) return;
    this.draw(e.offsetX, e.offsetY);
  }

  onMouseUp() {
    this.stopDrawing();
  }

  onMouseLeave() {
    this.stopDrawing();
  }

  // ── Touch Drawing Event Handlers (Tablet / Laptop) ───────────────────────────

  onTouchStart(e: TouchEvent) {
    e.preventDefault();
    if (e.touches.length === 0) return;
    const rect = this.canvasRef.nativeElement.getBoundingClientRect();
    const touch = e.touches[0];
    const x = touch.clientX - rect.left;
    const y = touch.clientY - rect.top;
    this.startDrawing(x, y);
  }

  onTouchMove(e: TouchEvent) {
    e.preventDefault();
    if (!this.isDrawing || e.touches.length === 0) return;
    const rect = this.canvasRef.nativeElement.getBoundingClientRect();
    const touch = e.touches[0];
    const x = touch.clientX - rect.left;
    const y = touch.clientY - rect.top;
    this.draw(x, y);
  }

  onTouchEnd() {
    this.stopDrawing();
  }

  // ── Drawing Logic ────────────────────────────────────────────────────────────

  private startDrawing(x: number, y: number) {
    this.isDrawing = true;
    this.ctx.beginPath();
    this.ctx.moveTo(x, y);
    this.hasDrawnSomething = true;
  }

  private draw(x: number, y: number) {
    this.ctx.lineTo(x, y);
    // Brush settings: white chalk, rounded caps, MNIST-aligned width (20px)
    this.ctx.strokeStyle = 'white';
    this.ctx.lineWidth = 20;
    this.ctx.lineCap = 'round';
    this.ctx.lineJoin = 'round';
    this.ctx.stroke();
  }

  private stopDrawing() {
    this.isDrawing = false;
  }

  // Clears the entire canvas board
  clearCanvas() {
    if (!this.ctx) return;

    // Background must be strictly black
    this.ctx.fillStyle = 'black';
    this.ctx.fillRect(0, 0, this.canvasRef.nativeElement.width, this.canvasRef.nativeElement.height);

    this.prediction = null;
    this.probabilities = [];
    this.apiLatency = null;
    this.errorMessage = null;
    this.hasDrawnSomething = false;

    // Reset empty pixel preview grid
    this.thumbnailPixels = Array(28).fill(0).map(() => Array(28).fill(0));
  }

  // ── Preprocessing and Server Communication ───────────────────────────────────

  sendToClassifier() {
    if (!this.hasDrawnSomething) {
      this.errorMessage = "Draw something on the board before submitting.";
      return;
    }

    this.isPending = true;
    this.errorMessage = null;
    const startTime = performance.now();

    try {
      const canvas = this.canvasRef.nativeElement;
      const width = canvas.width;
      const height = canvas.height;
      const imgData = this.ctx.getImageData(0, 0, width, height);
      const data = imgData.data;

      // 1. Find the bounding box of the drawing (R channel > 10) to isolate the digit
      let minX = width;
      let maxX = 0;
      let minY = height;
      let maxY = 0;
      let found = false;

      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const idx = (y * width + x) * 4;
          if (data[idx] > 10) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            found = true;
          }
        }
      }

      if (!found) {
        throw new Error("Empty canvas or drawing too faint.");
      }

      const boxW = maxX - minX + 1;
      const boxH = maxY - minY + 1;

      // 2. Resize to 20x20 pixels preserving aspect ratio (MNIST specification)
      const temp20 = document.createElement('canvas');
      temp20.width = 20;
      temp20.height = 20;
      const ctx20 = temp20.getContext('2d');

      if (!ctx20) {
        throw new Error("Failed to create the 20x20 resizing canvas context.");
      }

      // Fill background with black
      ctx20.fillStyle = 'black';
      ctx20.fillRect(0, 0, 20, 20);

      let scaledW = 20;
      let scaledH = 20;
      if (boxW > boxH) {
        scaledH = Math.round(20 * (boxH / boxW));
      } else {
        scaledW = Math.round(20 * (boxW / boxH));
      }
      if (scaledW < 1) scaledW = 1;
      if (scaledH < 1) scaledH = 1;

      // Draw the cropped bounding box centered onto the 20x20 canvas
      const dx = (20 - scaledW) / 2;
      const dy = (20 - scaledH) / 2;

      ctx20.drawImage(
        canvas,
        minX, minY, boxW, boxH, // box sorgente
        dx, dy, scaledW, scaledH // box destinazione
      );

      // 3. Extract pixel intensities and compute the Center of Mass on the 20x20 canvas
      const imgData20 = ctx20.getImageData(0, 0, 20, 20);
      const data20 = imgData20.data;

      let totalMass = 0;
      let sumX = 0;
      let sumY = 0;
      const intensities20: number[][] = Array(20).fill(0).map(() => Array(20).fill(0));

      for (let y = 0; y < 20; y++) {
        for (let x = 0; x < 20; x++) {
          const idx = (y * 20 + x) * 4;
          const intensity = data20[idx] / 255.0; // [0.0, 1.0]
          intensities20[y][x] = intensity;
          totalMass += intensity;
          sumX += x * intensity;
          sumY += y * intensity;
        }
      }

      // Centroid coordinates (default to center if empty)
      let cx = 10;
      let cy = 10;
      if (totalMass > 0) {
        cx = sumX / totalMass;
        cy = sumY / totalMass;
      }

      // 4. Translate onto the 28x28 grid, placing the centroid at (14.0, 14.0)
      const grid28: number[][] = Array(28).fill(0).map(() => Array(28).fill(0));
      const ox = 14.0 - cx;
      const oy = 14.0 - cy;

      for (let y = 0; y < 20; y++) {
        for (let x = 0; x < 20; x++) {
          const val = intensities20[y][x];
          if (val > 0) {
            const targetX = Math.round(x + ox);
            const targetY = Math.round(y + oy);
            if (targetX >= 0 && targetX < 28 && targetY >= 0 && targetY < 28) {
              grid28[targetY][targetX] = val;
            }
          }
        }
      }

      // 5. 3x3 Gaussian blur to smooth edges (reproduces MNIST grayscale anti-aliasing)
      const finalGrid: number[][] = Array(28).fill(0).map(() => Array(28).fill(0));
      const blurKernel = [
        [1 / 16, 2 / 16, 1 / 16],
        [2 / 16, 4 / 16, 2 / 16],
        [1 / 16, 2 / 16, 1 / 16]
      ];

      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          let sum = 0;
          for (let ky = -1; ky <= 1; ky++) {
            for (let kx = -1; kx <= 1; kx++) {
              const px = x + kx;
              const py = y + ky;
              if (px >= 0 && px < 28 && py >= 0 && py < 28) {
                sum += grid28[py][px] * blurKernel[ky + 1][kx + 1];
              }
            }
          }
          // Apply a slight brightness boost (x1.25) to preserve the stroke luminance
          finalGrid[y][x] = Math.min(1.0, sum * 1.25);
        }
      }

      // 6. Flatten the 2D grid into a 1D vector of 784 floats
      const normalizedPixels: number[] = [];
      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          normalizedPixels.push(finalGrid[y][x]);
        }
      }

      this.thumbnailPixels = finalGrid;

      // 7. HTTP POST request sending the 784-element flat float array
      const payload = { pixels: normalizedPixels };

      this.http.post<{ digit: number; probabilities: number[] }>('http://localhost:8080/classify', payload)
        .subscribe({
          next: (res) => {
            this.prediction = res.digit;
            this.probabilities = res.probabilities || [];
            this.apiLatency = Math.round(performance.now() - startTime);
            this.isPending = false;
          },
          error: (err) => {
            console.error(err);
            this.errorMessage = "Cannot reach the C++ server. Make sure it is running (Option 5 in the menu) on localhost:8080.";
            this.isPending = false;
          }
        });

    } catch (e: any) {
      this.errorMessage = "Error during image processing: " + e.message;
      this.isPending = false;
    }
  }

  // Helper to compute confidence percentage for the bar chart
  getProbabilityPercent(prob: number): string {
    if (isNaN(prob)) return '0%';
    return `${Math.round(prob * 100)}%`;
  }
}
