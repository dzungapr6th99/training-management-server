import { expect, test, type Page } from "@playwright/test";

async function rosOnline(page: Page) {
  // Explicit transport fixture: these UI tests do not emulate ROS execution.
  await page.routeWebSocket("**/api/ros/ws", (ws) => {
    ws.send(
      JSON.stringify({
        type: "status",
        data: { running: true, subscriptions: [], publishers: [], traffic: [] },
      }),
    );
  });
}

test("chat publishes a command and displays the returned step count", async ({
  page,
}) => {
  await rosOnline(page);
  await page.route("**/api/vla/models", (route) =>
    route.fulfill({
      json: [{ id: "test-arm", model: "smolvla", version: "v1" }],
    }),
  );
  await page.route("**/api/vla/commands", async (route) => {
    expect(route.request().postDataJSON()).toEqual({
      profileId: "test-arm",
      task: "hold position",
    });
    await route.fulfill({ json: { publishedSteps: 12 } });
  });
  await page.goto("/chat");
  await page.getByLabel("Instruction", { exact: true }).fill("hold position");
  await page.getByRole("button", { name: "Send instruction" }).click();
  await expect(page.getByRole("log")).toContainText(
    "Published 12 motion steps to ROS.",
  );
});

test("chat recovers as the backend restarts and the model warms up", async ({ page }) => {
  await rosOnline(page);
  await page.clock.install();
  let backend: "restarting" | "warming" | "ready" = "restarting";
  await page.route("**/api/vla/models", (route) => {
    if (backend === "restarting") {
      return route.fulfill({
        status: 503,
        json: { message: "Agent restarting" },
      });
    }
    return route.fulfill({
      json: backend === "warming" ? [] : [{ id: "test-arm", model: "act", version: "v1" }],
    });
  });
  await page.goto("/chat");
  const instruction = page.getByLabel("Instruction", { exact: true });
  await expect(page.getByText("Agent restarting")).toBeVisible();
  await expect(instruction).toBeDisabled();
  backend = "warming";
  await page.clock.fastForward(5000);
  await expect(page.getByText("Waiting for a VLA checkpoint", { exact: false })).toBeVisible();
  await expect(page.getByText("Agent restarting")).toHaveCount(0);
  backend = "ready";
  await page.clock.fastForward(5000);
  await expect(instruction).toBeEnabled();
});

test("Stop shows Stopping until the command finishes", async ({ page }) => {
  await rosOnline(page);
  let finish!: () => void;
  const completion = new Promise<void>((resolve) => {
    finish = resolve;
  });
  await page.route("**/api/vla/models", (route) =>
    route.fulfill({
      json: [{ id: "test-arm", model: "smolvla", version: "v1" }],
    }),
  );
  await page.route("**/api/vla/commands", async (route) => {
    await completion;
    await route.fulfill({ json: { publishedSteps: 1 } });
  });
  await page.route("**/api/vla/stop", (route) =>
    route.fulfill({ json: { stopping: true } }),
  );
  await page.goto("/chat");
  await page.getByLabel("Instruction", { exact: true }).fill("hold position");
  await page.getByRole("button", { name: "Send instruction" }).click();
  await page.getByRole("button", { name: "Stop VLA" }).click();
  await expect(page.getByRole("status")).toContainText("Stopping");
  await expect(page.getByRole("button", { name: "Stop VLA" })).toBeDisabled();
  finish();
  await expect(page.getByRole("log")).toContainText(
    "Published 1 motion steps to ROS.",
  );
});

test("real backend with ROS disabled prevents chat submission and returns 503", async ({
  page,
  request,
}) => {
  await page.route("**/api/vla/models", (route) =>
    route.fulfill({
      json: [{ id: "test-arm", model: "smolvla", version: "v1" }],
    }),
  );
  await page.goto("/chat");
  await page.getByLabel("Instruction", { exact: true }).fill("hold position");
  await expect(
    page.getByRole("button", { name: "Send instruction" }),
  ).toBeDisabled();
  await expect(
    page.getByText("ROS is offline. Connect ROS to send an instruction."),
  ).toBeVisible();
  const response = await request.post("/backend/api/vla/commands", {
    data: { profileId: "test-arm", task: "hold position" },
  });
  expect(response.status()).toBe(503);
  expect(await response.json()).toEqual({
    message: "ROS or VLA is unavailable",
  });
});

test("chat displays real backend 503 if ROS goes offline after status", async ({
  page,
}) => {
  // Stale running status allows the request; the VLA route uses the real backend.
  await rosOnline(page);
  await page.route("**/api/vla/models", (route) =>
    route.fulfill({
      json: [{ id: "test-arm", model: "smolvla", version: "v1" }],
    }),
  );
  await page.goto("/chat");
  await page.getByLabel("Instruction", { exact: true }).fill("hold position");
  await page.getByRole("button", { name: "Send instruction" }).click();
  await expect(page.getByRole("log")).toContainText(
    "ROS or VLA is unavailable",
  );
});

test("chat negotiates WHEP and releases the previous camera", async ({
  page,
}) => {
  const session = "/api/camera/session/00000000-0000-0000-0000-000000000001";
  // Camera playback is independent of the robot inventory finishing its refresh.
  await page.route("**/api/v1/robot-profiles/list?*", () => {});
  await page.addInitScript(() => {
    class FixturePeer extends EventTarget {
      iceGatheringState = "complete";
      connectionState = "new";
      localDescription: RTCSessionDescriptionInit | null = null;
      onconnectionstatechange: (() => void) | null = null;
      addTransceiver() {}
      async createOffer() {
        return { type: "offer", sdp: "v=0\r\n" };
      }
      async setLocalDescription(offer: RTCSessionDescriptionInit) {
        this.localDescription = offer;
      }
      async setRemoteDescription(answer: RTCSessionDescriptionInit) {
        if (answer.type !== "answer" || answer.sdp !== "test answer") {
          throw new Error("Invalid WHEP answer");
        }
        this.connectionState = "connected";
        this.onconnectionstatechange?.();
        document.querySelector("video")?.dispatchEvent(new Event("playing"));
      }
      close() {
        this.connectionState = "closed";
      }
    }
    Object.defineProperty(window, "RTCPeerConnection", { value: FixturePeer });
  });
  await page.route("**/backend/api/camera", (route) =>
    route.fulfill({
      json: [
        { name: "camera1", available: false },
        { name: "camera2", available: false },
      ],
    }),
  );
  await page.route("**/backend/api/camera/*/whep", async (route) => {
    expect(route.request().method()).toBe("POST");
    expect(route.request().headers()["content-type"]).toBe("application/sdp");
    expect(route.request().postData()).toContain("v=0");
    await route.fulfill({
      status: 201,
      headers: { location: session },
      body: "test answer",
    });
  });
  await page.route("**" + session, (route) => route.fulfill({ status: 204 }));
  await page.goto("/chat");
  await expect(page.getByRole("region", { name: "Live camera" })).toBeVisible();
  await expect(page.getByLabel("Robot camera")).toBeVisible();
  await expect(page.getByText("Live", { exact: true })).toBeVisible();
  const removed = page.waitForRequest(
    (request) =>
      request.method() === "DELETE" && request.url().endsWith(session),
  );
  const secondOffer = page.waitForRequest("**/backend/api/camera/camera2/whep");
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("camera2");
  await Promise.all([removed, secondOffer]);
  await expect(page.getByText("Live", { exact: true })).toBeVisible();
});
