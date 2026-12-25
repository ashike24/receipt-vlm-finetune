# Example predictions

The first two test receipts where the 800-receipt model gets all three key fields right, then the first two where it does not. Raw model output, shortened to 700 characters.

## Test receipt 0

**Ground truth**

```json
{"total": "60.000", "subtotal": "60.000", "tax": "5.455", "items": [{"name": "-TICKET CP", "price": "60.000"}]}
```

**Zero-shot VLM**

````
```json
{
  "total": "60,000",
  "subtotal": "60,000",
  "tax": "5,455",
  "items": [
    {
      "name": "EDC CIMG NIAGA No: xx7730",
      "price": "60,000"
    }
  ]
}
```
````

**OCR + LLM**

````
{
  "total": "-60.000",
  "subtotal": "60.000",
  "tax": "5.455",
  "items": [
    {
      "name": "TICKETCP",
      "price": "60.000"
    }
  ]
}
````

**Fine-tuned (200)**

````
{"total": "60.000", "subtotal": "60.000", "tax": "5.455", "items": [{"name": "TICKET CP", "price": "60.000"}]}
````

**Fine-tuned (800)**

````
{"total": "60.000", "subtotal": "60.000", "tax": "5.455", "items": [{"name": "TICKET CP", "price": "60.000"}]}
````

## Test receipt 1

**Ground truth**

```json
{"total": "91000", "subtotal": null, "tax": null, "items": [{"name": "J.STB PROMO", "price": "17500"}, {"name": "Y.B.BAT", "price": "46000"}, {"name": "Y.BASO PROM", "price": "27500"}]}
```

**Zero-shot VLM**

````
```json
{
  "total": "91000",
  "subtotal": "91000",
  "tax": "null",
  "items": [
    {
      "name": "J.STB PROMO",
      "price": "17500"
    },
    {
      "name": "Y.B.BAT",
      "price": "46000"
    },
    {
      "name": "Y.BASO PROM",
      "price": "27500"
    }
  ]
}
```
````

**OCR + LLM**

````
{
  "total": "91000",
  "subtotal": null,
  "tax": null,
  "items": [
    {
      "name": "J.STB PROMO",
      "price": "17500"
    },
    {
      "name": "Y.B.BAT",
      "price": "46000"
    },
    {
      "name": "Y.BASO PROM",
      "price": "27500"
    }
  ]
}
````

**Fine-tuned (200)**

````
{"total": "91000", "subtotal": null, "tax": null, "items": [{"name": "J.STB PROMO", "price": "17500"}, {"name": "Y.BAT", "price": "46000"}, {"name": "Y.BASO PROM", "price": "27500"}]}
````

**Fine-tuned (800)**

````
{"total": "91000", "subtotal": null, "tax": null, "items": [{"name": "J.STB PROMO", "price": "17500"}, {"name": "Y.BAT", "price": "46000"}, {"name": "Y.BASO PROM", "price": "27500"}]}
````

## Test receipt 2

**Ground truth**

```json
{"total": "28,000", "subtotal": "28,000", "tax": null, "items": [{"name": "JASMINE MT ( L )", "price": "24,000"}]}
```

**Zero-shot VLM**

````
```json
{
  "total": "28.000",
  "subtotal": "20.000",
  "tax": "8.000",
  "items": [
    {
      "name": "COCONUT JELLY",
      "price": "4.000"
    }
  ]
}
```
````

**OCR + LLM**

````
{
  "total": "1",
  "subtotal": "28,000",
  "tax": null,
  "items": [
    {
      "name": "SMINE MT(L）",
      "price": "24.000"
    },
    {
      "name": "UCONUT JELLY(L",
      "price": "4,000"
    }
  ]
}
````

**Fine-tuned (200)**

````
{"total": "28.000", "subtotal": "20.000", "tax": "8.000", "items": [{"name": "COCONUT JELLY (LIT)", "price": "4.000"}]}
````

**Fine-tuned (800)**

````
{"total": "28.000", "subtotal": "20.000", "tax": "8.000", "items": [{"name": "COCONUT JELLY (L),", "price": "4.000"}]}
````

## Test receipt 4

**Ground truth**

```json
{"total": "174,600", "subtotal": "194,000", "tax": null, "items": [{"name": "ICE BLACKCOFFE", "price": "82,000"}, {"name": "AVOCADO COFFEE", "price": "61,000"}, {"name": "CHIKEN KATSU FF", "price": "51,000"}]}
```

**Zero-shot VLM**

````
```json
{
  "total": "194,000",
  "subtotal": "174,600",
  "tax": "19,400",
  "items": [
    {
      "name": "ICE BLACKCOFFEE",
      "price": "82,000"
    },
    {
      "name": "AVOCADO COFFEE",
      "price": "47,000"
    },
    {
      "name": "CHICKEN KATSBUFF",
      "price": "51,000"
    }
  ]
}
```
````

**OCR + LLM**

````
{
  "total": "200,000",
  "subtotal": "174,600",
  "tax": null,
  "items": [
    {
      "name": "ICE BLACKCDFFE",
      "price": "82,000"
    },
    {
      "name": "AVOCADO COFFEE",
      "price": "61,000"
    },
    {
      "name": "Uee CHIKEN KATSU FF",
      "price": "51,000"
    },
    {
      "name": "BUST8TAL",
      "price": "194,000"
    },
    {
      "name": "IN002510",
      "price": "19,400"
    },
    {
      "name": "eR TOTAV",
      "price": "174,600"
    }
  ]
}
````

**Fine-tuned (200)**

````
{"total": "174,600", "subtotal": "154,000", "tax": "19,400", "items": [{"name": "ICE BLACKCOFFEE", "price": "82,000"}, {"name": "AVOCADO COFFEE", "price": "47,000"}, {"name": "CHICKEN KATSBUFF", "price": "51,000"}]}
````

**Fine-tuned (800)**

````
{"total": "174,600", "subtotal": "154,000", "tax": "19,400", "items": [{"name": "ICE BLACKCOFFEE", "price": "82,000"}, {"name": "AVOCADO COFFEE", "price": "47,000"}, {"name": "CHICKEN KATSUUFF", "price": "51,000"}]}
````
