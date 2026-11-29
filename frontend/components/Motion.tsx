"use client";
import { useEffect } from "react";
import Lenis from "lenis";
import { usePathname } from "next/navigation";

export default function Motion() {
  const path = usePathname();
  useEffect(() => {
    const media = matchMedia("(prefers-reduced-motion: reduce)");
    let scroll: Lenis | undefined;
    function configure() {
      scroll?.destroy();
      if (media.matches) return;
      scroll = new Lenis({ autoRaf: true, anchors: true, duration: 0.85 });
    }
    configure();
    media.addEventListener("change", configure);
    return () => {
      scroll?.destroy();
      media.removeEventListener("change", configure);
    };
  }, [path]);
  return null;
}
