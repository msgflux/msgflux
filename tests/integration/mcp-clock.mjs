// Run alongside @modelcontextprotocol/server 2.6 and zod 4.
import { McpServer } from "@modelcontextprotocol/server";
import { serveStdio } from "@modelcontextprotocol/server/stdio";
import { EventsExtension } from "@modelcontextprotocol/server/ext/events";
import { z } from "zod";

const events = new EventsExtension({ defaultNextPollMs: 1000 });
const ticks = events.registerEvent("clock.tick", {
  emitOnly: true,
  payloadSchema: z.object({ tick: z.number() }),
});
setInterval(() => ticks.emit({ data: { tick: Date.now() } }), 500).unref();
serveStdio(() => new McpServer(
  { name: "clock", version: "1.0.0" }, { extensions: [events] },
));
