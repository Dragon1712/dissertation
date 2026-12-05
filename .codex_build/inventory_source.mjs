import fs from "node:fs/promises";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";
const p = await PresentationFile.importPptx(await FileBlob.load("D:/Coding/大论文/高自强-开题.pptx"));
const info = await p.inspect({kind:"slide,textbox,table,chart,notes", maxChars:200000});
const lines = String(info.ndjson ?? info).split("\n").filter(Boolean);
const rows=[]; let current=null;
for (const line of lines) { try { const o=JSON.parse(line); if (o.kind==='slide') { current={slideIndex:o.slideIndex, id:o.id, title:o.title, layout:o.layout, backgroundColor:o.backgroundColor, text:[], tables:[], charts:[], notes:''}; rows.push(current); } else if(current && o.kind==='textbox') current.text.push({id:o.id,name:o.name,placeholder:o.placeholder||null,position:o.position,text:o.text,style:o.style}); else if(current && o.kind==='table') current.tables.push({id:o.id,name:o.name,position:o.position,rows:o.rows,cols:o.cols,preview:o.preview}); else if(current && o.kind==='chart') current.charts.push({id:o.id,name:o.name,position:o.position}); else if(current && o.kind==='notes') current.notes=o.text; } catch {} }
await fs.writeFile("D:/Coding/大论文/.codex_build/source_inventory.json",JSON.stringify(rows,null,2),"utf8");
console.log(JSON.stringify(rows.map(r=>({slideIndex:r.slideIndex,title:r.title,layout:r.layout?.name,texts:r.text.map(t=>t.text).filter(Boolean),tables:r.tables.map(t=>t.preview),notes:r.notes})),null,2));
