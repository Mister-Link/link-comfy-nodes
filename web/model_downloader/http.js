/** The request never got a real answer from ComfyUI (offline, server restarting, tunnel down). */
export class ConnectionError extends Error {}

const GATEWAY_STATUSES = new Set([502, 503, 504, 520, 521, 522, 523, 524, 530]);

/**
 * fetch() for this extension's endpoints. Returns the parsed JSON whatever the HTTP
 * status, since the backend explains its own errors there; otherwise throws an Error
 * whose message can be shown as is.
 */
export async function fetchJson(url, options = {}) {
  let resp;
  try {
    // These endpoints never redirect. Cloudflare Access does, when the login expires.
    resp = await fetch(url, { ...options, redirect: "manual" });
  } catch {
    throw new ConnectionError("Can't reach ComfyUI. Your connection dropped or the server is offline.");
  }
  if (resp.type === "opaqueredirect") {
    throw new Error("Your login has expired. Reload the page to sign in again."); // waiting won't fix it
  }
  if (GATEWAY_STATUSES.has(resp.status)) {
    throw new ConnectionError(
      `ComfyUI isn't responding (error ${resp.status}). It may be starting up, or the tunnel to it is down.`);
  }
  let text;
  try {
    text = await resp.text();
  } catch {
    throw new ConnectionError("The connection to ComfyUI dropped partway through. Try again.");
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(resp.status === 404
      ? "ComfyUI is running, but the model downloader isn't loaded. Check its startup log."
      : `ComfyUI sent a reply this window can't read (HTTP ${resp.status}).`);
  }
}
