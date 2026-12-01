FROM node:24-slim AS builder

WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

ARG NEXT_PUBLIC_USE_JOBS=true
ARG DOPPEL_INTERNAL_API_ORIGIN
ENV NEXT_PUBLIC_USE_JOBS=${NEXT_PUBLIC_USE_JOBS}
ENV DOPPEL_INTERNAL_API_ORIGIN=${DOPPEL_INTERNAL_API_ORIGIN}

RUN npx next build --webpack

FROM node:24-slim AS runner

WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

COPY --from=builder /app/package.json ./package.json
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/.next ./.next
COPY --from=builder /app/public ./public
COPY --from=builder /app/next.config.ts ./next.config.ts

EXPOSE 3000
CMD ["npm", "run", "start"]
