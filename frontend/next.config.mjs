/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    // In local dev, proxy /api/* to the local FastAPI backend (http://127.0.0.1:8000).
    // In production, proxy to NEXT_PUBLIC_API_URL or API_PROXY_TARGET (Google Cloud Run backend)
    // if configured so same-origin /api/* calls also resolve cleanly.
    const rawTarget =
      process.env.NEXT_PUBLIC_API_URL ||
      process.env.API_PROXY_TARGET ||
      (process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : "");
    const target = rawTarget.replace(/\/+$/, "");
    if (!target) return [];

    return [{ source: "/api/:path*", destination: `${target}/:path*` }];
  },
};

export default nextConfig;
