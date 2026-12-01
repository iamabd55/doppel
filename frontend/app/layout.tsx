import type { Metadata } from "next";
import "@fontsource-variable/plus-jakarta-sans/wght.css";
import "@fontsource-variable/fraunces/wght-italic.css";
import "./globals.css";

const title = "Doppel · Photo forensics";
const description = "Check photos for copy-move edits with three detectors and inspect the highlighted regions.";

export const metadata: Metadata = {
  metadataBase: new URL(process.env.DOPPEL_SITE_ORIGIN || "http://localhost:3000"),
  title,
  description,
  openGraph: {
    title,
    description,
    type: "website",
    images: [{ url: "/assets/launch-study.png", width: 640, height: 427, alt: "Launch photo with an intentionally duplicated tower" }],
  },
  icons: { icon: "/assets/favicon.svg" },
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>

        {children}
      </body>
    </html>
  );
}
