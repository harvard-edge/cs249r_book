import { describe, expect, test } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import NapkinCalc from "../NapkinCalc";
import { INTERCONNECTS } from "@/lib/hardware";

// Regression (2026-12-18 final audit): the AllReduce mode used H100 NVLink for
// every accelerator. Expected times are rebuilt from the ring formula
// 2 (g - 1) / g * size / bandwidth with 70B params x 2 bytes over 8 devices.
function ringMs(linkName: string): string {
  const bw = INTERCONNECTS.find(i => i.name === linkName)!.bandwidth_gbs;
  return ((2 * 7) / 8 * (70 * 2) / bw * 1000).toFixed(1);
}

function allreduceFor(device: string) {
  render(<NapkinCalc defaultOpen />);
  fireEvent.click(screen.getByText("AllReduce Time"));
  const select = screen.getAllByRole("combobox")[0];
  fireEvent.change(select, { target: { value: String(Array.from(select.querySelectorAll("option")).findIndex(o => o.textContent === device)) } });
  fireEvent.change(screen.getAllByRole("textbox")[1], { target: { value: "8" } });
}

describe("NapkinCalc AllReduce uses the selected device's own link", () => {
  test.each([
    ["H100 SXM", "NVLink H100"],
    ["A100 80GB", "NVLink A100"],
    ["B200", "NVLink B200"],
  ])("%s rides %s", (device, link) => {
    allreduceFor(device);
    expect(screen.getByText(`${ringMs(link)} ms`)).toBeTruthy();
    expect(screen.getByText(new RegExp(link))).toBeTruthy();
  });

  test("a device with no recorded node link is not modeled", () => {
    allreduceFor("AMD MI300X");
    expect(screen.getByText("not modeled")).toBeTruthy();
  });
});

// Codex re-audit 2026-12-18, N7: invalid GPU counts used to print estimates.
describe("NapkinCalc rejects invalid GPU counts", () => {
  test.each(["0", "-2", "1.5", "", "abc"])("%j shows no estimate", (value) => {
    allreduceFor("H100 SXM");
    fireEvent.change(screen.getAllByRole("textbox")[1], { target: { value } });
    expect(screen.getByText("check inputs")).toBeTruthy();
    expect(screen.queryByText(/ ms$/)).toBeNull();
  });

  test("1e2 is read as 100 GPUs, not 1", () => {
    allreduceFor("H100 SXM");
    fireEvent.change(screen.getAllByRole("textbox")[1], { target: { value: "1e2" } });
    expect(screen.getByText(/across 100 GPUs/)).toBeTruthy();
  });
});

// Codex second re-audit 2026-12-18, F12.
describe("NapkinCalc rejects lossy counts and overflowing results", () => {
  test("a count that only rounds to a whole number is rejected", () => {
    allreduceFor("H100 SXM");
    fireEvent.change(screen.getAllByRole("textbox")[1], { target: { value: "1.00000000000000001" } });
    expect(screen.getByText("check inputs")).toBeTruthy();
  });

  test("1.5e1 is a whole count of 15", () => {
    allreduceFor("H100 SXM");
    fireEvent.change(screen.getAllByRole("textbox")[1], { target: { value: "1.5e1" } });
    expect(screen.getByText(/across 15 GPUs/)).toBeTruthy();
  });

  test("an overflowing estimate shows no number", () => {
    allreduceFor("H100 SXM");
    fireEvent.change(screen.getAllByRole("textbox")[0], { target: { value: "1e308" } });
    expect(screen.getByText("check inputs")).toBeTruthy();
    expect(screen.queryByText(/Infinity/)).toBeNull();
  });
});
