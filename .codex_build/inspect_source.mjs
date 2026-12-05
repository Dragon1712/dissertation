import fs from "node:fs/promises";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";
const p = await PresentationFile.importPptx(await FileBlob.load("D:/Coding/大论文/高自强-开题.pptx"));
const info = await p.inspect({kind:"slide,textbox,shape,image,table,chart,notes,thread,layout", maxChars:50000});
console.log(info.ndjson ?? info);
