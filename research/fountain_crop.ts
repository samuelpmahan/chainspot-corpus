import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { PNG } from 'pngjs';
import { proposeSingleImageCrop } from '../src/lib/stitch/autoCrop';

function sha256(bytes: Buffer): string {
  return createHash('sha256').update(bytes).digest('hex');
}

function cropOne(inputPath: string, outputDir: string) {
  const raw = readFileSync(inputPath);
  const png = PNG.sync.read(raw);
  const { width, height } = png;
  const gray = new Uint8Array(width * height);
  for (let i = 0, p = 0; p < gray.length; i += 4, p += 1) {
    gray[p] = (png.data[i] * 0.299 + png.data[i + 1] * 0.587 + png.data[i + 2] * 0.114 + 0.5) | 0;
  }
  const proposal = proposeSingleImageCrop({ widthPx: width, heightPx: height, gray, scale: 1 });
  const topPx = proposal.insets?.topPx ?? 0;
  const bottomPx = proposal.insets?.bottomPx ?? 0;
  const leftPx = proposal.insets?.leftPx ?? 0;
  const rightPx = proposal.insets?.rightPx ?? 0;
  const croppedWidth = width - leftPx - rightPx;
  const croppedHeight = height - topPx - bottomPx;
  const out = new PNG({ width: croppedWidth, height: croppedHeight });
  for (let y = 0; y < croppedHeight; y += 1) {
    const srcStart = ((y + topPx) * width + leftPx) * 4;
    const dstStart = y * croppedWidth * 4;
    out.data.set(png.data.subarray(srcStart, srcStart + croppedWidth * 4), dstStart);
  }
  mkdirSync(outputDir, { recursive: true });
  const stem = basename(inputPath).replace(/\.PNG$/i, '');
  const outputPath = join(outputDir, `${stem}.crop.png`);
  const encoded = PNG.sync.write(out);
  writeFileSync(outputPath, encoded);
  return {
    inputPath: resolve(inputPath),
    outputPath: resolve(outputPath),
    rawSha256: sha256(raw),
    cropSha256: sha256(encoded),
    input: { widthPx: width, heightPx: height },
    insets: { topPx, bottomPx, leftPx, rightPx },
    crop: { widthPx: croppedWidth, heightPx: croppedHeight }
  };
}

const args = process.argv.slice(2);
if (args.length < 3) {
  throw new Error('Usage: fountain-crop-study.ts <output-dir> <image1.PNG> [image2.PNG ...]');
}
const outputDir = resolve(args[0]);
const rows = args.slice(1).map((path) => cropOne(resolve(path), outputDir));
writeFileSync(join(outputDir, 'crop-manifest.json'), `${JSON.stringify(rows, null, 2)}\n`);
console.log(JSON.stringify(rows, null, 2));
