import fs from "node:fs/promises";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";
const out="D:/Coding/大论文/.codex_build/source_renders";
await fs.mkdir(out,{recursive:true});
const p=await PresentationFile.importPptx(await FileBlob.load("D:/Coding/大论文/高自强-开题.pptx"));
for (let i=0;i<p.slides.items.length;i++) {
 const slide=p.slides.items[i];
 const blob=await slide.export({format:"png",scale:1});
 await fs.writeFile(`${out}/slide-${String(i+1).padStart(2,"0")}.png`,new Uint8Array(await blob.arrayBuffer()));
}
const montage=await p.export({format:"webp",montage:true,scale:0.5});
await fs.writeFile("D:/Coding/大论文/.codex_build/source_montage.webp",new Uint8Array(await montage.arrayBuffer()));
console.log(`rendered ${p.slides.items.length}`);
