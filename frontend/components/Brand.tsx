export default function Brand({ dark = false }: { dark?: boolean }) {
  return (
    <a className="brand" href="/" aria-label="Doppel home">
      <img
        src={dark ? "/assets/doppel-dark.svg" : "/assets/doppel.svg"}
        width="110"
        height="41"
        alt="Doppel"
      />
    </a>
  );
}
