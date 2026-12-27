// Starts the page: the key of the session, the open project and the frame around the pages.
import { createTransport, launchToken } from "../transport.js";
import { createFiles } from "./frame/files.js";
import { openFrame } from "./frame/frame.js";
import { text } from "./frame/text.js";
import { keepTheme } from "./frame/theme.js";
import { button, element } from "./frame/controls.js";
import { pages } from "./pages/index.js";

keepTheme();

function message(title, ...more) {
  document.body.replaceChildren(element("main", { class: "message" }, element("h1", {}, title), ...more));
}

async function start() {
  let token;
  try { token = launchToken(); } catch { message(text.start.storage); return; }
  if (!token) { message(text.start.noKey); return; }
  const transport = createTransport(token);
  try {
    const files = createFiles(transport, await transport.request("/project"));
    document.body.replaceChildren();
    await openFrame(document.body, { transport, files, pages });
  } catch (error) {
    if (error.status === 403) message(text.start.ended);
    else message(text.start.failed, element("p", { role: "alert" }, error.message), button(text.start.again, start));
  }
}

start();
