// Render using PDF.js without external CMap assets, as a strict viewer test.
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const modules='C:/Users/25390/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const require=createRequire(path.join(modules,'package.json'));
const canvasLib=require('@napi-rs/canvas');
for(const key of ['DOMMatrix','ImageData','Path2D']) globalThis[key]=canvasLib[key];
const pdfjs=await import(pathToFileURL(path.join(modules,'pdfjs-dist/legacy/build/pdf.mjs')));
const [file,prefix,mode='first']=process.argv.slice(2);
const document=await pdfjs.getDocument({data:new Uint8Array(fs.readFileSync(file)),disableFontFace:true,useSystemFonts:false}).promise;
const pages=mode==='all'?Array.from({length:document.numPages},(_,i)=>i+1):[1];
for(const n of pages){
 const page=await document.getPage(n);const viewport=page.getViewport({scale:1.5});
 const canvas=canvasLib.createCanvas(Math.ceil(viewport.width),Math.ceil(viewport.height));
 await page.render({canvasContext:canvas.getContext('2d'),viewport}).promise;
 fs.writeFileSync(`${prefix}-${String(n).padStart(2,'0')}.png`,canvas.toBuffer('image/png'));
}
console.log(JSON.stringify({pages:document.numPages,rendered:pages,renderer:'PDF.js; no external CMaps; font outlines mode'}));
