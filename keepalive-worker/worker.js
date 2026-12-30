export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(fetch("https://fuerte-custom-voice-agent.onrender.com/api/ping"));
  },
  async fetch() {
    const r = await fetch("https://fuerte-custom-voice-agent.onrender.com/api/ping");
    return new Response(await r.text(), {
      status: r.status,
      headers: { "content-type": "application/json" },
    });
  },
};
