import AuthSectionThree from "./components/ui/auth-section-3";

export default function Demo() {
  return (
    <AuthSectionThree
      onSearch={(query) => {
        console.log("Searching BIS standard for:", query);
        window.location.href = `/app?query=${encodeURIComponent(query)}`;
      }}
      onOpenVoice={() => {
        console.log("Opening Voice input modal");
        window.location.href = "/app#voice";
      }}
      onOpenLabs={() => {
        console.log("Opening Nearby Labs Map");
        window.location.href = "/app#nearby-labs";
      }}
    />
  );
}
