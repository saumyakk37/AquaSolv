document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-smiles]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = document.getElementById("smilesInput");
      if (input) {
        input.value = button.dataset.smiles;
        input.focus();
      }
    });
  });
});
