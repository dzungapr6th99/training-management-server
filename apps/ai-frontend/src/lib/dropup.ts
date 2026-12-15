"use client";

import { useEffect } from "react";

/**
 * Hai drop-up ở góc dưới bên trái (menu tài khoản trên rail, hộp Hàng chờ) nằm chồng chỗ nhau: mở cái này thì đóng cái kia.
 * Báo bằng một sự kiện trên `window` để hai component không phải biết nhau.
 */
const EVENT = "gt:dropup-open";

export type DropupId = "account" | "queue";

export function announceDropup(id: DropupId) {
  window.dispatchEvent(new CustomEvent<DropupId>(EVENT, { detail: id }));
}

/** Đóng drop-up `id` khi một drop-up khác vừa mở. `close` nên ổn định (useCallback hoặc setter của useState). */
export function useCloseOnOtherDropup(id: DropupId, close: () => void) {
  useEffect(() => {
    const onOpen = (e: Event) => {
      if ((e as CustomEvent<DropupId>).detail !== id) close();
    };
    window.addEventListener(EVENT, onOpen);
    return () => window.removeEventListener(EVENT, onOpen);
  }, [id, close]);
}
