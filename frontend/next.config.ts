import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  allowedDevOrigins: ["127.0.0.1", "localhost"],
  async rewrites() {
    const api = process.env.DOPPEL_INTERNAL_API_ORIGIN;
    return api ? [{ source: "/api/v1/:path*", destination: `${api.replace(/\/$/, "")}/api/v1/:path*` }] : [];
  },
};

export default nextConfig;
