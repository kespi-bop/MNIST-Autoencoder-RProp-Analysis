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

  // Stati del modello e dell'interfaccia
  prediction: number | null = null;
  probabilities: number[] = [];
  isPending = false;
  errorMessage: string | null = null;
  apiLatency: number | null = null;

  // Anteprima 28x28 del disegno
  thumbnailPixels: number[][] = Array(28).fill(0).map(() => Array(28).fill(0));
  hasDrawnSomething = false;

  constructor(private http: HttpClient) { }

  ngAfterViewInit() {
    const canvas = this.canvasRef.nativeElement;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) {
      this.errorMessage = "Impossibile inizializzare il contesto Canvas 2D.";
      return;
    }
    this.ctx = context;
    this.clearCanvas();
  }

  // ── Gestione Eventi Disegno (Mouse) ──────────────────────────────────────────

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

  // ── Gestione Eventi Disegno (Touch per Tablet/Convertibili) ───────────────────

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

  // ── Logica del Disegno ────────────────────────────────────────────────────────

  private startDrawing(x: number, y: number) {
    this.isDrawing = true;
    this.ctx.beginPath();
    this.ctx.moveTo(x, y);
    this.hasDrawnSomething = true;
  }

  private draw(x: number, y: number) {
    this.ctx.lineTo(x, y);
    // Impostazioni del pennello: gesso bianco, punte arrotondate, larghezza allineata con MNIST (20px)
    this.ctx.strokeStyle = 'white';
    this.ctx.lineWidth = 20;
    this.ctx.lineCap = 'round';
    this.ctx.lineJoin = 'round';
    this.ctx.stroke();
  }

  private stopDrawing() {
    this.isDrawing = false;
  }

  // Ripulisce completamente la lavagna
  clearCanvas() {
    if (!this.ctx) return;

    // Lo sfondo deve essere rigorosamente nero
    this.ctx.fillStyle = 'black';
    this.ctx.fillRect(0, 0, this.canvasRef.nativeElement.width, this.canvasRef.nativeElement.height);

    this.prediction = null;
    this.probabilities = [];
    this.apiLatency = null;
    this.errorMessage = null;
    this.hasDrawnSomething = false;

    // Ripristina l'anteprima pixel vuota
    this.thumbnailPixels = Array(28).fill(0).map(() => Array(28).fill(0));
  }

  // ── Preprocessing e Invio al Server ──────────────────────────────────────────

  sendToClassifier() {
    if (!this.hasDrawnSomething) {
      this.errorMessage = "Disegna qualcosa sulla lavagna prima di inviare.";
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

      // 1. Trova il bounding box del disegno (canale R > 10) per isolare la cifra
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
        throw new Error("Lavagna vuota o disegno troppo tenue.");
      }

      const boxW = maxX - minX + 1;
      const boxH = maxY - minY + 1;

      // 2. Ridimensionamento a 20x20 pixel mantenendo l'aspect ratio (specifiche MNIST)
      const temp20 = document.createElement('canvas');
      temp20.width = 20;
      temp20.height = 20;
      const ctx20 = temp20.getContext('2d');

      if (!ctx20) {
        throw new Error("Impossibile creare il contesto della canvas di ridimensionamento 20x20.");
      }

      // Riempie lo sfondo di nero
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

      // Disegna il bounding box ritagliato e centrato nella canvas 20x20
      const dx = (20 - scaledW) / 2;
      const dy = (20 - scaledH) / 2;

      ctx20.drawImage(
        canvas,
        minX, minY, boxW, boxH, // box sorgente
        dx, dy, scaledW, scaledH // box destinazione
      );

      // 3. Estrazione intensità e calcolo del baricentro (Center of Mass) sulla canvas 20x20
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

      // Coord del baricentro (default al centro se vuoto)
      let cx = 10;
      let cy = 10;
      if (totalMass > 0) {
        cx = sumX / totalMass;
        cy = sumY / totalMass;
      }

      // 4. Riposizionamento su griglia 28x28 spostando il baricentro in posizione (14.0, 14.0)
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

      // 5. Sfocamento Gaussiano 3x3 per addolcire i bordi (creare sfumature in scala di grigi allineate con l'anti-aliasing MNIST)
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
          // Applichiamo un leggero boost (x1.25) per preservare la luminosità della linea principale
          finalGrid[y][x] = Math.min(1.0, sum * 1.25);
        }
      }

      // 6. Appiattimento della griglia in un vettore unidimensionale di 784 float
      const normalizedPixels: number[] = [];
      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          normalizedPixels.push(finalGrid[y][x]);
        }
      }

      this.thumbnailPixels = finalGrid;

      // 7. Comunicazione HTTP POST inviando l'array flat di 784 float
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
            this.errorMessage = "Impossibile comunicare con il server C++. Assicurati che sia avviato (Opzione 5 nel menu) su localhost:8080.";
            this.isPending = false;
          }
        });

    } catch (e: any) {
      this.errorMessage = "Errore durante l'elaborazione dell'immagine: " + e.message;
      this.isPending = false;
    }
  }

  // Helper per calcolare la percentuale di confidenza per le barre
  getProbabilityPercent(prob: number): string {
    if (isNaN(prob)) return '0%';
    return `${Math.round(prob * 100)}%`;
  }
}
